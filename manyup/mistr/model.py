"""The MiSTR model: tokenize -> encode -> decode, one encoder for every patch size.

    out0 = model.uniform(ms, ss, season, present)          coarse tokens only (the coarse pass)
    plan = selector(..., out0, ...)                        manyup.mistr.windows.Windows
    out  = model(ms, ss, season, present, plan)            coarse tokens + the plan's windows

Submodule names (mix, head, readout) match the legacy finetune_inject.InjectFT, so its
checkpoints load unchanged (load_legacy). Options before the cleanup (early exit, per-season
heads, date tokens, per-step tasks, a second pass, ...) are at the git tag pre-mistr-cleanup.
"""
from dataclasses import dataclass

import torch
from torch import nn

from exp.common.config import MODEL_SIZE_TO_ID
from exp.common.heads import Pa2PxHead
from exp.common.tasks import Task
from manyup.encoders.olmoearth import OlmoEarthEncoder, OlmoEarthInput, _to_device, crop_patches
from manyup.encoders.prithvi import MODELS as PRITHVI, PrithviOE
from manyup.mistr.encoder import OneWayEncoder, Packed
from manyup.mistr.decoder import AttentionPoolDecoder
from manyup.mistr.windows import LOOKUP_PS, TILE, Windows

LR_PS = 16          # the head maps a token to a 16 x 16 px block (finer tokens: area-pooled)
# ModelConfig fields kept for the run names until the rename, archived at these values
DEAD = {"inject_layer": 0, "date_tokens": False, "independent_steps": False, "season_heads": 0,
        "exit_layer": 0, "crop_time": "slot", "time_step": "slot", "second_pass": False,
        "detach_lr": False, "one_pass": False}


@dataclass
class ModelConfig:
    model_size: str = "tiny"       # an OlmoEarth size, or prithvi_tiny / prithvi_100m
    lr_patch: int = 16          # season token patch size (16, 14, 12, 10, 8, 6 or 4)
    # > 0: every picked window is tokenized as its sub-windows of this patch (Windows.split): the
    # selector still picks select.crop_px windows (e.g. ps4 seasons, 4 px windows, ps2 tokens)
    crop_patch: int = 0
    inject_layer: int = 0       # crops join the season tokens before this block
    date_tokens: bool = False   # a learned embedding marking raw-acquisition crops (date_type)
    # per-step tasks: encode every step ALONE (one sequence per (sample, step), no attention
    # across steps), as a single-image model sees a series; uniform tokens only (no crops)
    independent_steps: bool = False
    # > 0: that many per-season heads (one per season slot, copies of the shared head once the
    # weights are loaded) giving each season token's OWN map (selectors.season_maps): what the
    # selectors and the per-season loss (train.season_loss) read; the readout keeps the shared
    season_heads: int = 0
    # who attends to whom once crops join (manyup.mistr.encoder.OneWayEncoder attn): "joint" one sequence
    # per sample; "cross" crop tokens read only the season tokens; "cross_hr" + every crop
    # token of the sample. In both cross modes the season tokens never read crops, so inference
    # reuses the crop-free pass and pays for the crop tokens alone
    attn: str = "joint"
    # > 0: the crop-free pass (what the selectors read) exits after this block through an
    # ExitHead instead of running the whole model; the head is distilled online from the full
    # pass while training (MiSTR.exit_loss), so it tracks the fine-tuned backbone
    exit_layer: int = 0
    # a month crop's time slot: its season's ("slot"), or the season's plus the month's offset
    # from the season's middle in season lengths ("frac": -1/3, 0, 1/3 for 3-month seasons), so
    # the months of one season stay apart in the sin-cos time encoding (Prithvi has no month
    # encoding of its own; OlmoEarth's date crops already use fractional slots)
    crop_time: str = "slot"
    # a token's time step: its slot ("slot": a season its season index, a month crop its season's)
    # or its month index ("month": a month crop its own, a season token its season's mean month),
    # one time axis as in the monthly baselines
    time_step: str = "slot"
    hr_type: bool = True        # False: the crop tokens' learned embedding stays at zero
    months_prior: bool = True   # the readout's log(present months) prior on a season token
    # the head writes a lr_patch x lr_patch map per token (the season token's own footprint;
    # finer tokens area-pool it) instead of 16 x 16 (False; uneven adaptive pooling for season
    # patches that do not divide 16: 14, 12, 10, 6)
    coarse_head: bool = False
    # every month its own token, the monthly images in the season sample's place (the fixed
    # monthly models; legacy finetune_inject --lr_steps all). Only with RunConfig.fixed
    month_tokens: bool = False
    # the crop tokens' own copy of the blocks and final norm, for attn cross / cross_hr, starting
    # from the encoder's weights at stage 2: twice the parameters, the same compute
    second_pass: bool = False
    # attn cross / cross_hr: the blended loss stops at the season tokens, in the crop pass and the
    # readout, so they learn from train.lr_loss alone (with second_pass: no shared blocks)
    detach_lr: bool = False
    # attn cross / cross_hr, training: one season pass, in train mode with gradients, that the
    # selector reads and the crops reuse, instead of a no-grad eval pass and then a second one
    one_pass: bool = False


@dataclass
class MixedPassOutput:
    """The model's output on coarse tokens + fine tokens (the second pass, MiSTR's result).
    prediction       (B, C, 64, 64) class logits / regression values per pixel
    coarse_features  (B, NS, h, w, D) the final coarse tokens
    fine_features    (N, D) the final fine tokens, in window order"""
    prediction: torch.Tensor
    coarse_features: torch.Tensor
    fine_features: torch.Tensor


@dataclass
class CoarsePassOutput(MixedPassOutput):
    """The coarse pass (coarse tokens only): what the selector reads; fine_features is empty.
    coarse_tokens    the embedded coarse tokens, reused by the second pass at inference
    coarse_cache     one-way attention: the coarse tokens entering every block and the final
                     ones (OneWayEncoder.lr_trace), the keys / values the fine tokens read"""
    coarse_tokens: Packed | None = None
    coarse_cache: tuple | None = None


class MiSTR(nn.Module):
    new_modules: tuple[str, ...] = ()     # state keys load_legacy may not find (a baseline's own)

    def __init__(self, task: Task, cfg: ModelConfig, pretrained: bool = True):
        super().__init__()
        if task.per_step:
            raise ValueError("per-step tasks: archived with EuroMineNet (git tag pre-mistr-cleanup)")
        if cfg.lr_patch not in (4, 6, 8, 10, 12, 14, 16):
            raise ValueError(f"lr_patch {cfg.lr_patch}: 16, 14, 12, 10, 8, 6 or 4")
        dead = {k: getattr(cfg, k) for k, v in DEAD.items() if getattr(cfg, k) != v}
        if dead:
            raise ValueError(f"archived model options set (git tag pre-mistr-cleanup): {dead}")
        self.task, self.cfg = task, cfg
        if cfg.model_size in PRITHVI:   # Prithvi-EO-2.0, PI-resized (manyup.encoders.prithvi)
            encoder = PrithviOE(cfg.model_size, pretrained)
        else:
            encoder = OlmoEarthEncoder(MODEL_SIZE_TO_ID[cfg.model_size],
                                       OlmoEarthInput(task.olmoearth.modalities,
                                                      task.olmoearth.impute),
                                       LR_PS, TILE, name=cfg.model_size,
                                       pretrained=pretrained).encoder
        self.mix = OneWayEncoder(encoder, 0, "center", cfg.lr_patch, attn=cfg.attn)
        self.mix.hr_type.requires_grad_(cfg.hr_type)
        D = encoder.embedding_size
        # the head writes a head_px x head_px map per token: 16, or a ps32 token's own 32
        # (coarse_head: the season token's own patch)
        self.head_px = cfg.lr_patch if cfg.coarse_head else max(LR_PS, cfg.lr_patch)
        self.head = Pa2PxHead(task.reduction, D, task.num_outputs, self.head_px)
        # ps6 seasons cover the tile padded to 66 px (OneWayEncoder.embed): the readout works on
        # 2 px cells of that frame, crops placed lo px in, the map cropped back to the tile
        self.lo = (-(-TILE // cfg.lr_patch) * cfg.lr_patch - TILE) // 2
        self.readout = AttentionPoolDecoder(D, lr_px=self.head_px, base_px=cfg.lr_patch,
                                        months_prior=cfg.months_prior,
                                        **({"crop_px": 2, "out_px": TILE} if self.lo else {}))

    @property
    def readout0(self) -> nn.Module:
        """The readout of the coarse pass (the readout)."""
        return self.readout

    @property
    def device(self):
        return self.head.linear.weight.device

    # -- tokenize ---------------------------------------------------------------------------
    def tokenize_seasons(self, ss, season=None) -> Packed:
        """The coarse composites at the coarse patch size."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.mix.head_blocks(self.mix.embed(ss, self.cfg.lr_patch))

    def tokenize_crops(self, ms, plan: Windows, season, lr: Packed) -> Packed:
        """The plan's windows of the monthly images, one single-patch sequence each, placed at
        their pixel position and the time slot of their coarse step."""
        if plan.src != "months":
            raise ValueError(f"windows of {plan.src}: date crops are archived")
        crops = crop_patches(ms, plan.b, plan.t if plan.src_t is None else plan.src_t,
                             plan.py, plan.px, plan.patch, pixels=True)
        slot = season[plan.b, plan.t] if plan.slot is None else plan.slot
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hr = self.mix.embed(crops, plan.patch, slot=slot, py=plan.py + self.lo,
                                px=plan.px + self.lo)
            return self.mix.head_blocks(hr, lr, plan.b)

    # -- encode / decode --------------------------------------------------------------------
    def encode(self, lr: Packed, crops: list[tuple[Packed, Windows]], steps: int | None = None,
               lr_enc: tuple | None = None):
        """The transformer on every sample's coarse tokens and its fine tokens group by group
        (OneWayEncoder.tail_multi). -> (coarse tokens (B, NS, h, w, D), fine tokens (N, D) in
        group order). lr_enc: the coarse pass's OneWayEncoder.lr_trace (cross attn, inference)."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr_x, outs = self.mix.tail_multi(lr, [(hr, p.b) for hr, p in crops], lr_enc)
        lr_F = lr.pooled(lr_x).float()
        hr_F = [hr.pooled(x).float()[:, 0, 0, 0] for (hr, _), x in zip(crops, outs)]
        return lr_F, (torch.cat(hr_F) if hr_F else lr_F.new_zeros(0, lr_F.shape[-1]))

    def decode(self, lr_F, hr_F, plans: list[Windows], season, present, logw=None):
        """Every token through the head at its own patch size, pooled per pixel over the
        tokens covering it (AttentionPoolDecoder). plans: the non-empty crop groups, hr_F's order.

        One group and several follow the legacy conventions of a plain plan and of --level2
        respectively (footprints as ps4 cell counts, pixel positions only when a group is off
        the ps4 grid); they are kept apart to stay bit-exact with the legacy checkpoints."""
        return self._decode(lr_F, hr_F, plans, season, present, logw)

    def _decode(self, lr_F, hr_F, plans: list[Windows], season, present, logw=None):
        if not plans:
            z = torch.zeros(0, dtype=torch.long, device=lr_F.device)
            return self.readout(self.head.linear, lr_F, season, present, hr_F, (z,) * 4)
        if len(plans) == 1:
            p = plans[0]
            off = not p.on_grid or self.lo
            return self.readout(self.head.linear, lr_F, season, present, hr_F,
                                (p.b, p.t, p.y, p.x), logw, torch.ones_like(p.b),
                                hr_px=(p.py + self.lo, p.px + self.lo) if off else None,
                                hr_fp=p.patch)
        if logw is not None:
            raise ValueError("crop gates with several crop groups: not ported")
        cat = lambda f: torch.cat([f(p) for p in plans])                         # noqa: E731
        idx = tuple(cat(lambda p, i=i: (p.b, p.t, p.y, p.x)[i]) for i in range(4))
        sizes = cat(lambda p: torch.full_like(p.b, p.cells))
        off = any(p.patch < LOOKUP_PS or p.offgrid for p in plans) or self.lo
        return self.readout(self.head.linear, lr_F, season, present, hr_F, idx, None, sizes,
                            hr_px=(cat(lambda p: p.py + self.lo), cat(lambda p: p.px + self.lo))
                            if off else None,
                            hr_fp=cat(lambda p: torch.full_like(p.b, p.patch)) if off
                            else plans[0].patch)

    # -- passes -----------------------------------------------------------------------------
    def _inputs(self, ms, ss, season, present):
        dev = self.device
        ms, season, present = _to_device(ms, dev, torch.bfloat16), season.to(dev), present.to(dev)
        if self.cfg.month_tokens:       # every month its own slot, the monthly images as tokens
            B, T = present.shape
            return ms, ms, torch.arange(T, device=dev).expand(B, T).contiguous(), present
        return ms, _to_device(ss, dev, torch.bfloat16), season, present

    def uniform(self, ms, ss, season, present) -> CoarsePassOutput:
        """The season tokens alone (the plan with no crops): what a selector reads. Eval mode and
        bfloat16 throughout, as the legacy crop-free pass (InjectFT._crop_free). Call it OUTSIDE
        any autocast region: autocast caches its bfloat16 weight copies until the outermost
        region exits, and copies made under no_grad would leave the next pass's weights without
        gradients."""
        if torch.is_autocast_enabled():
            raise RuntimeError("MiSTR.uniform inside an autocast region (see docstring)")
        ms, ss, season, present = self._inputs(ms, ss, season, present)
        was = self.training
        if was:             # (eval() walks every module: skipped when already in eval mode)
            self.eval()
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lr = self.tokenize_seasons(ss, season)
                lr_enc = None
                if self.cfg.attn.startswith("cross"):   # (= encode(lr, []), its trace kept)
                    lr_enc = self.mix.lr_trace(lr)
                    lr_F = lr.pooled(lr_enc[1]).float()
                    hr_F = lr_F.new_zeros(0, lr_F.shape[-1])
                else:
                    lr_F, hr_F = self.encode(lr, [], ss.timestamps.shape[1])
                logits = self.decode(lr_F, hr_F, [], season, present).float()
        finally:
            if was:
                self.train()
        return CoarsePassOutput(logits, lr_F, hr_F, lr, lr_enc)

    def split(self, plan: Windows | list[Windows], logw=None):
        """-> the non-empty crop groups, each window split into model.crop_patch sub-windows
        (the crop gate log-weights repeated with them)."""
        plans = [p for p in ([plan] if isinstance(plan, Windows) else plan) if len(p)]
        cp = self.cfg.crop_patch
        if not cp or not any(p.patch > cp for p in plans):
            return plans, logw
        if logw is not None:
            logw = logw.repeat_interleave((plans[0].patch // cp) ** 2)
        return [p.split(cp) if p.patch > cp else p for p in plans], logw

    def forward(self, ms, ss, season, present, plan: Windows | list[Windows], logw=None,
                dates=None, seasons: Packed | None = None, lr_enc: tuple | None = None) -> MixedPassOutput:
        """plan: one window group, or several (APT: two patch sizes). dates: unused (archived
        date crops). seasons / lr_enc: the coarse pass's embedded tokens and trace, reused at
        inference (they carry no gradient: never in training)."""
        if dates is not None:
            raise ValueError("date crops are archived (git tag pre-mistr-cleanup)")
        if ((seasons is not None or lr_enc is not None)
                and (self.training or torch.is_grad_enabled())):
            raise ValueError("forward(seasons=/lr_enc=...) reuses no-grad tokens: inference only")
        ms, ss, season, present = self._inputs(ms, ss, season, present)
        plans, logw = self.split(plan, logw)
        lr = self.tokenize_seasons(ss, season) if seasons is None else seasons
        crops = [(self.tokenize_crops(ms, p, season, lr), p) for p in plans]
        lr_F, hr_F = self.encode(lr, crops, ss.timestamps.shape[1], lr_enc)
        return MixedPassOutput(self.decode(lr_F, hr_F, plans, season, present, logw), lr_F, hr_F)


def load_legacy(model: MiSTR, ckpt: str) -> list[str]:
    """Load checkpoints/<ckpt>.pt of a legacy InjectFT run; -> the legacy keys not used here
    (selector heads, residual scorers, ...)."""
    sd = torch.load(f"checkpoints/{ckpt}.pt", map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    extra = [k for k in own if k not in sd and model.new_modules
             and k.startswith(model.new_modules)]
    missing = [k for k in own if k not in sd and k not in extra]
    if missing:
        raise KeyError(f"{ckpt}: missing {missing[:5]}")
    model.load_state_dict({k: sd[k] for k in own if k in sd}, strict=not extra)
    return sorted(k for k in sd if k not in own)
