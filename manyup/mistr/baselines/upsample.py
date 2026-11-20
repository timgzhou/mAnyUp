"""Feature upsamplers on a fixed model: AnyUp (wimmerth/anyup, pretrained on RGB encoders) and
Upsample Anything (per-image test-time fit, upstream's code path in manyup.upsamplers.jbu), with
bilinear as the control.

    tokens (B, S, h, w, D)   the fixed model's final tokens, seasons or months
    upsample                 each used step alone, guided by that step's own RGB composite, to
                             image resolution -> (B, S, D, P, P), as both papers do
    readout                  per pixel: a = score(f) (+ log months: model.months_prior);
                             out = sum_s softmax_s(a) head(f)

The head is a new per-pixel linear map, both papers' protocol; the score is the fixed model's
readout score. Guidance: per-frame 2-98 percentile stretch, not AnyUp's usual min-max (PASTIS's
-10000 nodata frames would set the range). Steps with no present month are not upsampled.
Upsample Anything's kernels depend on the guidance alone, so its output is a convex combination
of the tokens, like bilinear's: it can take a bilinear run's head and fit at test time only.

baseline.space predictions (upstream's prob_upsample cookbook; training-free): the fixed model's
own output as probabilities (regression: values), area-pooled to the token grid, upsampled in one
pass guided by the sample's mean RGB over its used steps. Logs of the result are the logits.

Upsample Anything's fit is elementwise arithmetic the MAC tracer does not see: fit_macs.

baseline.out_px o > 1 (features; AnyUp / bilinear): upsampled to a (P/o)^2 grid of o x o px cells,
not to pixels, and the head writes o x o px per cell (o^2 C outputs), MiSTR's head on a fine token.
Init (after_warm_start): the fixed model's head map (coarse_patch^2 px per token) area-pooled to
o x o, the way the decoder shrinks a fine token's map to its footprint.
"""
import torch
import torch.nn.functional as F
from torch import nn

from exp.bench.flop_trace import add_macs
from manyup.data.guidance import S2_RGB, GuidanceSpec, percentile_per_image
from manyup.mistr.baselines.base import BaselineModel, rgb_frames
from manyup.upsamplers import JBU, AnyUp

FIT_STEPS = 50              # upstream: updates 0 .. 50 of its loop
R_DISC = 197                # offsets within radius R_max = 8 (sigma starts at 16: all in reach)
# multiplications per (HR pixel, offset) of one kernel evaluation: rotation 4, spatial 4, range
# one per guide channel + 1; the backward pass about as many again
PAIR_MACS = 2 * (4 + 4 + 3 + 1)


def fit_macs(frames: int, H: int, D: int) -> float:
    """Upsample Anything on `frames` H x H frames: FIT_STEPS + 1 fit passes on the RGB guide
    (+ 3 output channels, each forward + backward), one render of D channels (one pass)."""
    px = frames * H * H * R_DISC
    return px * ((FIT_STEPS + 1) * (PAIR_MACS + 2 * 3) + PAIR_MACS // 2 + D)


class Bilinear(nn.Module):
    def upsample_frames(self, feats, guide, size):
        return F.interpolate(feats, size=size, mode="bilinear", align_corners=False)


def build_upsampler(name: str) -> nn.Module:
    if name == "bilinear":
        return Bilinear()
    if name == "anyup":
        return AnyUp(None)
    return JBU(GuidanceSpec({"S2": S2_RGB}, None, norm="percentile"), FIT_STEPS, "upa",
               range_sum=True)


class UpsampleModel(BaselineModel):
    new_modules = ("upsampler.", "pixel_head.")

    def __init__(self, task, cfg, pretrained: bool = True):
        super().__init__(task, cfg, pretrained)
        self.upsampler = build_upsampler(cfg.baseline.upsampler)
        self.out_px = cfg.baseline.out_px
        self.pixel_head = nn.Linear(self.mix.encoder.embedding_size,
                                    task.num_outputs * self.out_px ** 2)

    @torch.no_grad()
    def after_warm_start(self):
        """out_px > 1: the cell head = the warm fixed head's map pooled to out_px x out_px."""
        o, p, C = self.out_px, self.head.patch_size, self.task.num_outputs
        if o == 1:
            return
        if p % o:
            raise ValueError(f"baseline.out_px {o}: the head's {p} px map does not pool to it")
        lin = self.head.linear
        D = lin.in_features
        w = F.avg_pool2d(lin.weight.view(C, p, p, D).permute(0, 3, 1, 2).reshape(C * D, 1, p, p),
                         p // o).view(C, D, o, o).permute(0, 2, 3, 1).reshape(C * o * o, D)
        b = F.avg_pool2d(lin.bias.view(C, 1, p, p), p // o).reshape(C * o * o)
        self.pixel_head.weight.copy_(w)
        self.pixel_head.bias.copy_(b)

    def _inputs(self, ms, ss, season, present):
        ms, ss, season, present = super()._inputs(ms, ss, season, present)
        self._guide = rgb_frames(self.task, ss, self.cfg.coarse_patch)
        return ms, ss, season, present

    def _predictions(self, lr_F, hr_F, plans, season, present, months):
        """The fixed model's prediction -> token grid -> upsampled (B, C, 64, 64)."""
        z = super().decode(lr_F, hr_F, plans, season, present).float()
        B, C = z.shape[:2]
        P, lo = self._guide.shape[-1], self.lo
        cls = self.task.kind == "classification"
        z = F.pad(z.softmax(1) if cls else z, (lo,) * 4, mode="replicate")
        low = F.avg_pool2d(z, self.cfg.coarse_patch)
        w = (months > 0).float()[:, :, None, None, None]
        guide = percentile_per_image((self._guide * w).sum(1) / w.sum(1))
        if self.run_cfg.baseline.upsampler == "upa":
            add_macs(fit_macs(B, P, C))
        up = self.upsampler.upsample_frames(low, guide, (P, P))[..., lo:P - lo, lo:P - lo]
        return up.clamp(min=1e-8).log() if cls else up

    def decode(self, lr_F, hr_F, plans, season, present, logw=None):
        if plans:
            raise ValueError("upsample baseline: no crops")
        B, S, h, w, D = lr_F.shape
        P = self._guide.shape[-1]
        if self.run_cfg.baseline.space == "predictions":
            months = (F.one_hot(season.clamp(min=0), S).float()
                      * (present & (season >= 0)).float()[..., None]).sum(1)
            return self._predictions(lr_F, hr_F, plans, season, present, months)
        months = (F.one_hot(season.clamp(min=0), S).float()
                  * (present & (season >= 0)).float()[..., None]).sum(1)         # (B, S)
        used = months > 0
        guide = percentile_per_image(self._guide[used])                          # (N, 3, P, P)
        feats = lr_F[used].permute(0, 3, 1, 2).float().contiguous()              # (N, D, h, w)
        if self.run_cfg.baseline.upsampler == "upa":
            add_macs(fit_macs(len(feats), P, D))
        o = self.out_px
        if P % o:
            raise ValueError(f"baseline.out_px {o}: the {P} px frame is not whole cells")
        g = P // o
        up = self.upsampler.upsample_frames(feats, guide, (g, g)).permute(0, 2, 3, 1)
        a = self.readout._score(up).float()                                      # (N, g, g)
        if self.cfg.months_prior:       # (the legacy fixed models' log-months prior)
            a = a + months[used].log()[:, None, None]
        full = a.new_full((B, S, g, g), float("-inf"))
        full[used] = a
        z = self.pixel_head(up.float())                                     # (N, g, g, C o o)
        wgt = full.softmax(1)[used]
        out = z.new_zeros(B, g, g, z.shape[-1])
        out.index_add_(0, used.nonzero()[:, 0], z * wgt[..., None])
        C = z.shape[-1] // (o * o)                                               # (B, C, P, P)
        out = out.view(B, g, g, C, o, o).permute(0, 3, 1, 4, 2, 5).reshape(B, C, P, P)
        return out[..., self.lo:P - self.lo, self.lo:P - self.lo]
