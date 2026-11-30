"""PASTIS SOTA add-on (appendix only): spatial decoders on top of a trained MiSTR.

Kept apart from manyup.mistr on purpose: nothing here is used by the fixed / mixed-res runs
of the paper. SotaMiSTR subclasses MiSTR and changes ONLY the decoder of the mixed pass:

  * the coarse pass (model.uniform) still decodes with the original head, so the selector
    (coarse-pass uncertainty + a2d2) sees exactly what it was trained and calibrated on;
  * the mixed pass renders the tokens twice through the same per-pixel attention pool
    (manyup.mistr.decoder.AttentionPoolDecoder): once with the original head (19 class
    logits, `base`) and once with a new linear head D -> E * head_px^2 (an E-channel pixel
    embedding map, `emb`). The readout takes the head as an argument, so no code is copied;
  * the model.tile_px tiles of each 64 px sample are stitched back together, and a decoder
    with spatial context adds a residual to `base`:

      conv    out = base + UNet([emb, base])                                (pilot 1)
      query   out = base + s_c * <q_c, P(emb)>: 19 class queries cross-attend to the
              sample's whole mixed-resolution token set (coarse + fine tokens, each with a
              position / footprint / month embedding), masks = query . pixel embedding
              (Segmenter / Mask2Former-style mask classification, one query per class,
              no Hungarian matching)                                        (pilot 2)
      none    out = base (the control: the same continued training, no new decoder)

Both residuals start at exactly zero (zero-init output conv / per-class scale), so at
step 0 every arm reproduces the loaded checkpoint's predictions.
"""
from contextlib import contextmanager

import math
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from manyup.mistr.model import MiSTR


@contextmanager
def head_linear(head: nn.Module, linear: nn.Linear):
    """Temporarily route the readout through another linear head."""
    saved = head.linear
    head.linear = linear
    try:
        yield
    finally:
        head.linear = saved


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(32, cout),
                         nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(32, cout),
                         nn.GELU())


class ConvDecoder(nn.Module):
    """A small 3-level UNet on the stitched 64 px map; zero-init output."""

    def __init__(self, cin: int, cout: int, w: int = 128):
        super().__init__()
        self.e1, self.e2, self.e3 = conv_block(cin, w), conv_block(w, 2 * w), conv_block(2 * w, 2 * w)
        self.d2, self.d1 = conv_block(4 * w, 2 * w), conv_block(3 * w, w)
        self.out = nn.Conv2d(w, cout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        y2 = self.d2(torch.cat([F.interpolate(x3, scale_factor=2.0), x2], 1))
        y1 = self.d1(torch.cat([F.interpolate(y2, scale_factor=2.0), x1], 1))
        return self.out(y1)


def fourier(v: torch.Tensor, n: int = 6) -> torch.Tensor:
    """(..., k) in [0, 1] -> (..., 2 k n) sin / cos features."""
    f = (2.0 ** torch.arange(n, device=v.device, dtype=v.dtype)) * math.pi
    a = v[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class QueryLayer(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, kv, pad):
        h = self.n1(q)
        q = q + self.ca(h, kv, kv, key_padding_mask=pad, need_weights=False)[0]
        h = self.n2(q)
        q = q + self.sa(h, h, h, need_weights=False)[0]
        return q + self.ff(self.n3(q))


class QueryDecoder(nn.Module):
    """One query per class over the sample's mixed-resolution token set."""

    def __init__(self, D: int, emb: int, C: int, months: int, d: int = 256, layers: int = 3,
                 heads: int = 8):
        super().__init__()
        self.tok = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.pos = nn.Sequential(nn.Linear(4 * 6 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.month = nn.Embedding(months, d)
        self.q = nn.Parameter(torch.randn(C, d) * 0.02)
        self.layers = nn.ModuleList([QueryLayer(d, heads) for _ in range(layers)])
        self.qn = nn.LayerNorm(d)
        self.pix = nn.Sequential(nn.Conv2d(emb, d, 3, padding=1), nn.GroupNorm(32, d), nn.GELU(),
                                 nn.Conv2d(d, d, 1))
        self.scale = nn.Parameter(torch.zeros(C))
        self.d = d

    def forward(self, emb, feats, sample, yx, size, month, valid, B):
        """emb (B, E, P, P); token lists: feats (N, D), sample (N,) long, yx (N, 2) in [0, 1],
        size (N,) px, month (N,) long, valid (N,) bool."""
        dev = emb.device
        keep = valid.nonzero(as_tuple=True)[0]
        feats, sample, yx, size, month = (t[keep] for t in (feats, sample, yx, size, month))
        x = (self.tok(feats) + self.pos(torch.cat([fourier(yx), size.float().log2()[:, None]
                                                   / 4], -1)) + self.month(month))
        order = torch.argsort(sample, stable=True)
        s = sample[order]
        count = torch.bincount(s, minlength=B)
        L = int(count.max())
        slot = torch.arange(len(s), device=dev) - (torch.cumsum(count, 0) - count)[s]
        kv = x.new_zeros(B, L, self.d)
        kv[s, slot] = x[order]
        pad = torch.ones(B, L, dtype=torch.bool, device=dev)
        pad[s, slot] = False
        q = self.q[None].repeat(B, 1, 1)     # (not a view: the MAC counter trips on no-grad views)
        for layer in self.layers:
            q = layer(q, kv, pad)
        q = self.qn(q)
        p = self.pix(emb)                                                   # (B, d, P, P)
        m = torch.einsum("bcd,bdhw->bchw", q, p) / math.sqrt(self.d)
        return self.scale[None, :, None, None] * m


class SotaMiSTR(MiSTR):
    def __init__(self, task, cfg, decoder: str, emb: int = 64, months: int = 12,
                 pretrained: bool = False):
        super().__init__(task, cfg, pretrained)
        if decoder not in ("none", "conv", "query"):
            raise ValueError(decoder)
        self.decoder = decoder
        self.k = 64 // cfg.tile_px                     # tiles per side of a 64 px sample
        D = self.mix.encoder.embedding_size
        C = task.num_outputs
        self._mixed = False
        if decoder != "none":
            self.emb_linear = nn.Linear(D, emb * self.head_px ** 2)
        if decoder == "conv":
            self.dec = ConvDecoder(emb + C, C)
        elif decoder == "query":
            self.dec = QueryDecoder(D, emb, C, months)

    def new_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith(("emb_linear.", "dec."))]

    def forward(self, *a, **kw):
        self._mixed = True
        try:
            return super().forward(*a, **kw)
        finally:
            self._mixed = False

    def _decode(self, lr_F, hr_F, plans, season, present, logw=None):
        base = super()._decode(lr_F, hr_F, plans, season, present, logw)
        if not self._mixed or self.decoder == "none":
            return base
        with head_linear(self.head, self.emb_linear):
            emb = super()._decode(lr_F, hr_F, plans, season, present, logw)
        k = self.k
        st = lambda t: rearrange(t, "(b i j) c h w -> b c (i h) (j w)", i=k, j=k)  # noqa: E731
        L, E = st(base), st(emb)
        if self.decoder == "conv":
            out = L + self.dec(torch.cat([E, L], 1))
        else:
            out = L + self.dec(E, *self._tokens(lr_F, hr_F, plans, present), L.shape[0])
        return rearrange(out, "b c (i h) (j w) -> (b i j) c h w", i=k, j=k)

    def _tokens(self, lr_F, hr_F, plans, present):
        """Every final token of the mixed pass as (feature, sample, centre yx in [0, 1] of the
        64 px sample, footprint px, month, valid)."""
        k, tile = self.k, 64 // self.k
        Bt, NS, h, w, D = lr_F.shape
        dev = lr_F.device
        cp = tile // h
        bt = torch.arange(Bt, device=dev)
        ti, tj = (bt % (k * k)) // k, bt % k
        gy, gx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev),
                                indexing="ij")
        cy = (ti[:, None, None, None] * tile + (gy + 0.5) * cp).expand(Bt, NS, h, w)
        cx = (tj[:, None, None, None] * tile + (gx + 0.5) * cp).expand(Bt, NS, h, w)
        mon = torch.arange(NS, device=dev)[None, :, None, None].expand(Bt, NS, h, w)
        smp = (bt // (k * k))[:, None, None, None].expand(Bt, NS, h, w)
        val = present[:, :NS][:, :, None, None].expand(Bt, NS, h, w)
        feats = [lr_F.reshape(-1, D)]
        sample, ys, xs = [smp.flatten()], [cy.flatten()], [cx.flatten()]
        size = [torch.full((Bt * NS * h * w,), cp, device=dev)]
        month, valid = [mon.flatten()], [val.flatten()]
        if len(hr_F):
            feats.append(hr_F)
            for p in plans:
                b = p.b
                sample.append(b // (k * k))
                ys.append(((b % (k * k)) // k) * tile + p.py + p.patch / 2)
                xs.append((b % k) * tile + p.px + p.patch / 2)
                size.append(torch.full_like(b, p.patch))
                month.append(p.t)
                valid.append(torch.ones_like(b, dtype=torch.bool))
        cat = torch.cat
        yx = torch.stack([cat(ys).float(), cat(xs).float()], -1) / 64.0
        return (cat(feats).float(), cat(sample).long(), yx, cat(size).float(),
                cat(month).long().clamp(max=self.dec.month.num_embeddings - 1), cat(valid).bool())
