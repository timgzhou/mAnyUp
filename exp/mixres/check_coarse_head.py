"""model.coarse_head: the head writes a lr_patch x lr_patch map instead of 16 x 16.

A 16 px head followed by area pooling to P px is itself a linear map to P x P, so pooling the
16 px head's WEIGHTS (and bias) the same way gives a coarse head that computes the same
function. With those weights, the coarse model must reproduce the 16 px model's crop-free logits
and selector picks (season_maps feeds the entropy selector) at every pair, and its logits with
crops where the crop patch divides 16 (S16+S8, S8+S4); elsewhere the 16 px model pools 16 px to
the crop patch with uneven bins, which is what the flag changes.
Checked at every season patch the paper pairs use, on a real PASTIS val batch.

    python -m exp.mixres.check_coarse_head
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.common.tasks import TASKS
from manyup.mixres.config import RunConfig, apply_overrides, from_dict
from manyup.mixres.data import loader
from manyup.mixres.model import LR_PS, MixedResModel
from manyup.mixres.selectors import Context, build_selector

# (season patch, crop px, crop patch) of the paper pairs: S16+S8 ... S6+S3
PAIRS = [16, 14, 12, 10, 8, 6]


def pool(t, C, P):
    """(C * 16 * 16, ...) head rows -> (C * P * P, ...), pooled as the decoder pools maps."""
    rest = t.shape[1:]
    m = t.reshape(C, LR_PS, LR_PS, -1).permute(0, 3, 1, 2)                 # (C, D, 16, 16)
    m = F.avg_pool2d(m, LR_PS // P) if LR_PS % P == 0 else F.adaptive_avg_pool2d(m, P)
    return m.permute(0, 2, 3, 1).reshape(C * P * P, *rest)


def cfg_for(ps, coarse):
    """The final round's PASTIS config at season patch ps (q_s 1/4, seed 0), as launched."""
    f = next(Path("checkpoints/configs/simps").glob(
        f"mixres_pastis_ps{ps}_quadg-skip-qs0.25-*-nht-npr-s1o50_n0_c*_seed0_*.json"))
    c = from_dict(RunConfig, json.loads(f.read_text()))
    return apply_overrides(c, ["model.coarse_head=true"]) if coarse else c


def main():
    task, dev = TASKS["pastis"], "cuda"
    a, b_ = cfg_for(8, False), cfg_for(8, True)
    assert a.name() != b_.name() and "-ch" in b_.name(), (a.name(), b_.name())
    assert RunConfig().name() == apply_overrides(RunConfig(), ["model.coarse_head=false"]).name()
    batch = next(iter(loader(task, "val", 8, 2, False)))
    for ps in PAIRS:
        torch.manual_seed(0)
        ca, cb = cfg_for(ps, False), cfg_for(ps, True)
        ca.check(task.kind)
        cb.check(task.kind)
        m16 = MixedResModel(task, ca.model).to(dev).eval()
        mc = MixedResModel(task, cb.model).to(dev).eval()
        assert mc.head_px == ps and m16.head_px == LR_PS
        C = task.num_outputs
        sd = m16.state_dict()
        sd["head.linear.weight"] = pool(sd["head.linear.weight"], C, ps)
        sd["head.linear.bias"] = pool(sd["head.linear.bias"][:, None], C, ps)[:, 0]
        mc.load_state_dict(sd)
        torch.manual_seed(1)    # a non-zero readout score, so the pool weights matter
        for m in (m16, mc):
            torch.manual_seed(1)
            torch.nn.init.normal_(m.readout.score[1].weight, std=0.05)
        ex = (batch.ms, batch.ss)
        sels = [build_selector(c.select, m, ex) for c, m in ((ca, m16), (cb, mc))]
        with torch.no_grad():
            outs, plans, us, sel0 = [], [], [], None
            for m, s in zip((m16, mc), sels):
                ctx = Context.from_batch(m, batch)
                # a threshold from this batch (no training EMA yet): q_s of its windows
                u = s.threshold_values(ctx).float()
                us.append(u)
                lv = torch.linspace(0, 1, s.state.LEVELS, device=u.device)
                s.state.tab_s.copy_(torch.quantile(u, lv).to(s.state.tab_s.device))
                s.state.seen.fill_(1)
                sel = s(ctx)
                sel0 = sel0 or sel          # both models encode the 16 px model's picks
                out = m(batch.ms, batch.ss, batch.season, batch.present, sel0.plan, sel0.logw)
                outs.append((ctx.out0.logits.float(), out.logits.float()))
                plans.append(sel.plan)
        (l0a, l1a), (l0b, l1b) = outs
        pa, pb = ([p] if not isinstance(p, list) else p for p in plans)     # (one Plan per level)
        key = lambda ps_: {tuple(int(v) for v in r) for x in ps_          # noqa: E731
                           for r in torch.stack([x.b, x.t, x.py, x.px], 1).tolist()}
        ka, kb = key(pa), key(pb)
        diff = len(ka ^ kb) / max(len(ka | kb), 1)     # (bf16 noise can flip a window at the threshold)
        du = ((us[0] - us[1]).abs().max() / us[0].std()).item()  # window uncertainty vs its spread
        same = du < 0.1 and diff <= 0.05   # (bf16 head under autocast: ~1e-3 logit noise)
        d0, d1 = (l0a - l0b).abs().max().item(), (l1a - l1b).abs().max().item()
        scale = l1a.abs().mean().item()
        print(f"S{ps} ({ca.select.crop_px} px windows): crops {sum(len(x.b) for x in pa)}, picks differing {diff:.1%}, max |du|/std(u) {du:.1e}, "
              f"max |dlogit| crop-free {d0:.2e}, with crops {d1:.2e} (mean |logit| {scale:.2f}), "
              f"head params {m16.head.linear.weight.numel()} -> {mc.head.linear.weight.numel()}")
        assert same, f"S{ps}: uncertainty {du:.1e} std apart, {diff:.1%} of picks differ"
        # season tokens: always the same function. Crops: only where 16 px pools evenly (16, 8);
        # elsewhere the 16 px model pools 16 -> crop patch with uneven bins, which no P px head +
        # exact pooling reproduces -- the very difference the flag removes
        assert d0 < 5e-3, f"S{ps}: crop-free logits differ"     # (bf16 resolution)
        if LR_PS % ps == 0:
            assert d1 < 5e-3, f"S{ps}: logits with crops differ"
    print("ok: same picks and crop-free logits everywhere; same crop logits where 16 divides")


if __name__ == "__main__":
    main()
