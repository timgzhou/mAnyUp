"""MiSTR's encoder: OlmoEarth (or another backbone with mixres_embed) on a coarse token
sequence plus fine tokens of selected windows, with shared weights (paper Sec. 3.1, 3.3).

    embed       patch embedding + the backbone's encodings, packed (varlen, no padding). A
                fine token takes the time slot of the coarse step it belongs to, its own month,
                and the position of its CENTRE in the coarse frame (py + (ps - lr_ps) / 2), so
                a large patch sits at the mean position of the small patches that tile it
    tail_multi  the transformer blocks + final norm on the coarse tokens and the fine tokens:
                attn "joint"     one sequence per sample (fine and coarse tokens read each other)
                attn "cross"     the coarse sequence on its own; fine tokens read only their
                                 sample's coarse tokens at the same depth
                attn "cross_hr"  one-way attention: as cross, + every fine token of the sample
    In the cross modes the coarse tokens never read fine ones, so inference reuses the coarse
    pass (lr_trace) and pays only for the fine tokens. hr_type is a learned type embedding
    added to fine tokens (MiSTR keeps it at zero: model.hr_type off; GEOID's models learn it).

Everything runs through varlen FlashAttention: sequences are packed back to back (cu_seqlens),
so tokens never cross samples. The options before the cleanup (mid-network injection, box /
day-of-year encodings, oneway / overlap attention, a second pass, the selector and readout
modules) are at the git tag pre-mistr-cleanup.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from olmoearth_pretrain.data.constants import BASE_GSD, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue, TokensAndMasks
from olmoearth_pretrain.nn.encodings import get_1d_sincos_pos_encoding
from olmoearth_pretrain.nn.flexi_vit import PositionEncoding
from olmoearth_pretrain.nn.utils import get_cumulative_sequence_lengths
from torch import nn

from manyup.encoders.olmoearth import _pad_space, _spatial_size, pool_timestep


@dataclass
class Packed:
    """Valid tokens of S sequences, back to back."""
    x: torch.Tensor             # (N_valid, D)
    seqlens: torch.Tensor       # (S,) long
    keep: torch.Tensor          # (S, N) bool: which of each sequence's N token slots are valid
    dims: dict                  # modality -> token shape (S, h, w, [t,] bandsets, D)
    masks: dict                 # masked-modality name -> (S, h, w, [t,] bandsets) mask values
    yx: torch.Tensor | None = None  # crops: (S, 2) centre pixel (y, x) of each crop
    trace: list | None = None       # lr: its tokens entering each block of [0, L) (head_attn)
    typed: bool = False             # crops: hr_type already added (head_attn)

    def subset(self, sel: torch.Tensor) -> "Packed":
        """The sequences sel (S,) bool, their tokens included (crops: a part of the picks)."""
        tok = torch.repeat_interleave(sel, self.seqlens)
        return Packed(self.x[tok], self.seqlens[sel], self.keep[sel],
                      {m: (int(sel.sum()),) + tuple(d[1:]) for m, d in self.dims.items()},
                      {m: v[sel] for m, v in self.masks.items()},
                      None if self.yx is None else self.yx[sel], None, self.typed)

    def pooled(self, x: torch.Tensor | None = None) -> torch.Tensor:
        """(S, T, h, w, D): per step, mean over bandsets then over present modalities
        (manyup.encoders.olmoearth.pool_timestep, i.e. OlmoEarthEncoder's output)."""
        x = self.x if x is None else x
        S, N = self.keep.shape
        full = x.new_zeros(S * N, x.shape[-1])
        full[self.keep.flatten()] = x
        full = full.view(S, N, -1)
        per, i = {}, 0
        for m, shape in self.dims.items():
            n = 1
            for s in shape[1:-1]:
                n *= s
            per[m] = full[:, i:i + n].reshape(*shape[:-1], -1)
            i += n
        tam = TokensAndMasks(**per, **self.masks)
        T = next(iter(per.values())).shape[3]
        return torch.stack([pool_timestep(tam, t) for t in range(T)], 1)


_MONTH_START = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def sincos_2d(py: torch.Tensor, px: torch.Tensor, dim: int) -> torch.Tensor:
    """OlmoEarth's 2D spatial encoding at (possibly fractional) pixel positions -> (N, dim);
    equals get_2d_sincos_pos_encoding_with_resolution on a grid (x first, then y)."""
    return torch.cat([get_1d_sincos_pos_encoding(px.float(), dim // 2),
                      get_1d_sincos_pos_encoding(py.float(), dim // 2)], 1)


ATTN = ("joint", "cross", "cross_hr")
MAX_SEQS = 32768            # sequences per FlashAttention varlen call (see OneWayEncoder.blocks)


class OneWayEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, inject_layer: int = 0, pos: str = "center",
                 lr_ps: int = 16, attn: str = "joint"):
        super().__init__()
        if inject_layer != 0 or pos != "center":
            raise ValueError("OneWayEncoder: inject_layer 0, pos center (the rest is archived, git "
                             "tag pre-mistr-cleanup)")
        if attn not in ATTN:
            raise ValueError(f"attn {attn!r} not in {ATTN}")
        if not encoder.blocks[0].attn.use_flash_attn:
            raise ValueError("OneWayEncoder packs sequences for varlen FlashAttention")
        self.attn = attn
        self.encoder, self.L = encoder, 0
        self.hr_type = nn.Parameter(torch.zeros(encoder.embedding_size))
        self.pos, self.lr_ps = pos, lr_ps

    # -- embedding ------------------------------------------------------------------------
    def embed(self, sample: MaskedOlmoEarthSample, patch_size: int, slot: torch.Tensor | None = None,
              py: torch.Tensor | None = None, px: torch.Tensor | None = None,
              times: torch.Tensor | None = None) -> Packed:
        """Patch embedding + OlmoEarth's encodings, packed. For crops (T = 1, one patch each),
        `slot` (S,) replaces time slot 0 and (py, px) (S,) top-left pixel positions replace
        (0, 0) (moved to the crop's centre in the lr frame under pos "center"). `times` (S, T)
        replaces the time slots 0 .. T - 1 of a whole sequence."""
        enc = self.encoder
        if times is not None and hasattr(enc, "mixres_embed"):
            raise ValueError(f"{type(enc).__name__}: no time override for the season tokens")
        if slot is None and _spatial_size(sample) % patch_size:   # ps12 seasons on 64 px: the
            hs = _spatial_size(sample)                            # tile padded (readout out_px)
            sample = _pad_space(sample, -(-hs // patch_size) * patch_size)
        if hasattr(enc, "mixres_embed"):    # a non-OlmoEarth backbone tokenizes itself, tokens
            # placed at their centres (manyup.encoders.prithvi)
            x, mask, dims, masks = enc.mixres_embed(sample, patch_size, slot, py, px)
            keep = mask == MaskValue.ONLINE_ENCODER.value
            yx = (torch.stack([py, px], 1).float() + patch_size / 2) if slot is not None else None
            return Packed(x[keep], keep.sum(1), keep, dims, masks, yx)
        x = enc.patch_embeddings.forward(sample, patch_size)
        tokens, masks, dims = enc.split_tokens_masks_and_dims(x)
        tokens = enc.composite_encodings.forward(tokens, sample.timestamps, patch_size, BASE_GSD)
        if times is not None:
            n = enc.composite_encodings.embedding_dim_per_embedding_type
            S, T = times.shape
            d_time = (get_1d_sincos_pos_encoding(times.reshape(-1).float(), n).view(S, T, n)
                      - get_1d_sincos_pos_encoding(torch.arange(T, device=times.device), n))
            for m, t in tokens.items():
                if not Modality.get(m).is_multitemporal:
                    continue
                delta = t.new_zeros(S, T, t.shape[-1])
                delta[:, :, n:2 * n] = d_time.to(t.dtype)
                lead = (1,) * (t.ndim - 4)                                     # h, w if spatial
                tokens[m] = t + delta.view((S,) + lead + (T, 1, t.shape[-1]))
        if slot is not None:
            n = enc.composite_encodings.embedding_dim_per_embedding_type
            dev = next(iter(tokens.values())).device
            zero = torch.zeros_like(py)
            yx = torch.stack([py, px], 1).float() + patch_size / 2             # true centre
            py, px = (v.float() + (patch_size - self.lr_ps) / 2 for v in (py, px))  # centre
            d_time = (get_1d_sincos_pos_encoding(slot.float().to(dev), n)
                      - get_1d_sincos_pos_encoding(zero.float().to(dev), n))
            d_pos = sincos_2d(py.to(dev), px.to(dev), n) - sincos_2d(zero.to(dev), zero.to(dev), n)
            for m, t in tokens.items():
                if t.shape[1:4] != (1, 1, 1):
                    raise ValueError(f"crop tokens of {m} are {tuple(t.shape)}, want one patch")
                mod = Modality.get(m)
                delta = torch.zeros_like(t[:, 0, 0, 0, 0])                     # (S, D)
                if mod.is_multitemporal:
                    delta[:, n:2 * n] = d_time
                if mod.is_spatial:
                    delta[:, 3 * n:4 * n] = d_pos
                tokens[m] = t + delta[:, None, None, None, None].to(t.dtype)
        both = {**tokens, **masks}
        x, mask = enc.collapse_and_combine_hwtc(both)
        keep = mask == MaskValue.ONLINE_ENCODER.value
        return Packed(x[keep], keep.sum(1), keep, dims, masks, yx if slot is not None else None)

    # -- transformer ------------------------------------------------------------------------
    def blocks(self, x: torch.Tensor, seqlens: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
        if lo >= hi:
            return x
        if len(seqlens) > MAX_SEQS:      # FlashAttention's varlen kernel fails ("invalid
            # configuration argument") past ~65k sequences in one call (GEOID series: 64 chips x
            # ~1000 one-token crops); sequences are independent, so chunks give the same result
            ends = torch.cumsum(seqlens, 0)
            out = []
            for i in range(0, len(seqlens), MAX_SEQS):
                a = int(ends[i - 1]) if i else 0
                b = int(ends[min(i + MAX_SEQS, len(seqlens)) - 1])
                out.append(self.blocks(x[a:b], seqlens[i:i + MAX_SEQS], lo, hi))
            return torch.cat(out)
        cu = get_cumulative_sequence_lengths(seqlens)
        mx = int(seqlens.max())
        for blk in self.encoder.blocks[lo:hi]:
            x = blk(x=x, cu_seqlens=cu, max_seqlen=mx, attn_mask=None, rope_positions=None)
        return x

    def head_blocks(self, p: Packed, lr: Packed | None = None,
                    owner: torch.Tensor | None = None) -> Packed:
        """Blocks before the fine tokens join: none (they join at the first block)."""
        return p

    def _typed(self, p: Packed, dtype) -> torch.Tensor:
        return (p.x if p.typed else p.x + self.hr_type).to(dtype)

    def _lr_trace(self, x: torch.Tensor, seqlens: torch.Tensor, lo: int, hi: int
                  ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """blocks [lo, hi) on the lr sequences -> (their tokens entering each block, output)."""
        cu, mx, trace = get_cumulative_sequence_lengths(seqlens), int(seqlens.max()), []
        for blk in self.encoder.blocks[lo:hi]:
            trace.append(x)
            x = blk(x=x, cu_seqlens=cu, max_seqlen=mx, attn_mask=None, rope_positions=None)
        return trace, x

    def tail(self, lr: Packed, hr: Packed | None, owner: torch.Tensor | None
             ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """blocks [L, n) + norm on each lr sequence joined by the hr crops it owns
        (owner (N_crops,) = lr sequence index). -> (lr tokens (N_lr, D), hr tokens)."""
        if hr is None or owner is None or len(owner) == 0:
            return self.tail_multi(lr, [])[0], None
        lr_x, (hr_x,) = self.tail_multi(lr, [(hr, owner)])
        return lr_x, hr_x

    def tail_multi(self, lr: Packed, crop_sets: list[tuple[Packed, torch.Tensor]],
                   lr_enc: tuple[list[torch.Tensor], torch.Tensor] | None = None
                   ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """tail with several crop sets (e.g. month crops, S2 date crops, S1 date crops), each
        (Packed, owner (N_set,)); every lr sequence is joined by the crops of every set it
        owns. -> (lr tokens (N_lr, D), [tokens of each set]). lr_enc: lr_trace(lr) of the
        crop-free pass, reused by the attn modes where lr never reads crops."""
        S = len(lr.seqlens)
        crop_sets = [(p, o) for p, o in crop_sets if o is not None and len(o)]
        if not crop_sets:
            if lr_enc is not None and self.attn != "joint":     # the crop-free pass itself
                return lr_enc[1], []
            return self.encoder.norm(self.blocks(lr.x, lr.seqlens, self.L,
                                                 len(self.encoder.blocks))), []
        if self.attn != "joint":
            return self._tail_oneway(lr, crop_sets, lr_enc)
        dev = lr.x.device
        seq = torch.cat([torch.repeat_interleave(torch.arange(S, device=dev), lr.seqlens)]
                        + [torch.repeat_interleave(o.to(dev), p.seqlens) for p, o in crop_sets])
        x = torch.cat([lr.x] + [self._typed(p, lr.x.dtype) for p, _ in crop_sets])
        order = torch.argsort(seq, stable=True)          # each sample: its lr, then its crops
        y = self.blocks(x[order], torch.bincount(seq, minlength=S), self.L,
                        len(self.encoder.blocks))
        out = torch.empty_like(y)
        out[order] = y
        out = self.encoder.norm(out)
        sizes = [len(lr.x)] + [len(p.x) for p, _ in crop_sets]
        parts = list(torch.split(out, sizes))
        return parts[0], parts[1:]

    def lr_trace(self, lr: Packed) -> tuple[list[torch.Tensor], torch.Tensor]:
        """blocks [L, n) + norm on the lr sequences alone -> (their tokens entering each block,
        the normed output): what tail_multi(lr_enc=...) reuses."""
        trace, x = self._lr_trace(lr.x, lr.seqlens, self.L, len(self.encoder.blocks))
        return trace, self.encoder.norm(x)

    def _tail_oneway(self, lr: Packed, crop_sets: list[tuple[Packed, torch.Tensor]],
                     lr_enc: tuple[list[torch.Tensor], torch.Tensor] | None = None
                     ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """tail_multi for attn "cross" / "cross_hr": the coarse sequence on its own (or
        lr_enc, its earlier run), the fine tokens reading it."""
        trace, x_lr = self.lr_trace(lr) if lr_enc is None else lr_enc
        outs = self._cross_blocks(lr, trace, crop_sets, self.L, self.attn == "cross_hr")
        return x_lr, [self.encoder.norm(o) for o in outs]

    def _cross_blocks(self, lr: Packed, trace: list[torch.Tensor],
                      crop_sets: list[tuple[Packed, torch.Tensor]], lo: int, with_hr: bool
                      ) -> list[torch.Tensor]:
        """Blocks lo, lo + 1, .. (one per entry of trace = the lr tokens entering that block)
        on the crop tokens alone, with the blocks' own weights: varlen FlashAttention with the
        crop tokens of each sample as queries and, as keys / values, that sample's lr tokens
        (with_hr: + all of its crop tokens). -> each set's tokens."""
        import flash_attn                   # (looked up per call: exp.bench.flop_trace wraps it)
        S, dev = len(lr.seqlens), lr.x.device
        x_c = torch.cat([self._typed(p, lr.x.dtype) for p, _ in crop_sets])
        crop_len = torch.cat([p.seqlens for p, _ in crop_sets])                # (C,)
        owner = torch.cat([o.to(dev) for _, o in crop_sets])                   # (C,)
        t_s = torch.repeat_interleave(owner, crop_len)                         # token -> sample
        order = torch.argsort(t_s, stable=True)                                # queries by sample
        n_q = torch.bincount(t_s, minlength=S)
        n_k = lr.seqlens + (n_q if with_hr else 0)
        cu_q, cu_k = (get_cumulative_sequence_lengths(n) for n in (n_q, n_k))
        if with_hr:                         # keys: each sample's lr tokens, then its crop tokens
            k_seq = torch.cat([torch.repeat_interleave(torch.arange(S, device=dev), lr.seqlens),
                               t_s[order]])
            k_order = torch.argsort(k_seq, stable=True)
        max_q, max_k = int(n_q.max()), int(n_k.max())     # (once: a GPU -> CPU sync each)
        for blk, x_lr in zip(self.encoder.blocks[lo:], trace):
            a = blk.attn
            if a.attn_drop.p or PositionEncoding.is_rope(a.position_encoding):
                raise ValueError("cross attention: no attention dropout, absolute positions")
            heads = lambda v: v.view(len(v), a.num_heads, -1)                  # noqa: E731
            n_lr, n_c = blk.norm1(x_lr), blk.norm1(x_c[order])
            q = a.q_norm(heads(a.q(n_c)))
            k, v = a.k_norm(heads(a.k(n_lr))), heads(a.v(n_lr))
            if with_hr:
                k = torch.cat([k, a.k_norm(heads(a.k(n_c)))])[k_order]
                v = torch.cat([v, heads(a.v(n_c))])[k_order]
            out = flash_attn.flash_attn_varlen_func(
                q, k.to(q.dtype), v.to(q.dtype), cu_q, cu_k, max_q, max_k, softmax_scale=a.scale)
            y = torch.empty_like(x_c)
            y[order] = blk.ls1(a.proj_drop(a.proj(out.reshape(len(out), -1)))).to(x_c.dtype)
            x_c = x_c + blk.drop_path(y)
            x_c = x_c + blk.drop_path(blk.ls2(blk.mlp(blk.norm2(x_c))))
        return list(torch.split(x_c, [len(p.x) for p, _ in crop_sets]))
