"""The GEOID code (exp/geoidchange) builds `manyup.inject.MixedResOE` and calls embed (with `times`,
or crop `slot` / `py` / `px`), lr_trace, tail_multi and _typed. Check the cleaned-up encoder gives
the same numbers as the tag's, IN ONE PROCESS (bf16 rounding differs between processes): build the
old one from the --ref checkout, run, unload its modules, build the new one with the same weights.

    python -m exp.mistr.check_geoid_encoder --ref /scratch/timz/mAnyUp/.worktrees/reference
"""
import argparse
import sys

import torch


def unload():
    for k in [k for k in sys.modules if k == "manyup" or k.startswith(("manyup.", "exp."))]:
        del sys.modules[k]


def run(seed_state=None):
    from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
    from exp.common.config import MODEL_SIZE_TO_ID
    from manyup.encoders.olmoearth import OlmoEarthEncoder, OlmoEarthInput, _timestamps, crop_patches
    from manyup.inject import MixedResOE

    inp = OlmoEarthInput({"S1": "sentinel1"})
    torch.manual_seed(0)
    enc = OlmoEarthEncoder(MODEL_SIZE_TO_ID["tiny"], inp, 16, 64, name="tiny").encoder
    mix = MixedResOE(enc, 0, "center", 16, attn="cross_hr").cuda().eval()
    if seed_state is None:
        with torch.no_grad():
            mix.hr_type.normal_()
        seed_state = {k: v.clone() for k, v in mix.state_dict().items()}
    mix.load_state_dict(seed_state)

    g = torch.Generator().manual_seed(1)
    B, H, T = 3, 64, 6
    s1 = torch.randn(B, H, H, T, 2, generator=g)
    mask = torch.full_like(s1, MaskValue.ONLINE_ENCODER.value)
    mask[1, :, :, 4:] = MaskValue.MISSING.value
    days = torch.cumsum(torch.randint(6, 25, (B, T), generator=g), 1)
    s = MaskedOlmoEarthSample(sentinel1=s1.cuda(), sentinel1_mask=mask.cuda(),
                              timestamps=_timestamps(days).cuda())
    rel = ((days - days[:, :1]).float() / 6).cuda()
    cp = 8
    bb = torch.tensor([0, 0, 1, 2, 2]).cuda()
    ct = torch.tensor([0, 3, 2, 5, 1]).cuda()
    yy = torch.tensor([0, 16, 8, 40, 56]).cuda()
    xx = torch.tensor([8, 24, 0, 32, 48]).cuda()
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lr = mix.embed(s, 16, times=rel)
        trace, enc_out = mix.lr_trace(lr)
        out["lr_tokens"] = lr.x
        out["trace"] = torch.stack(trace)
        out["lr_out"] = enc_out
        hr = mix.embed(crop_patches(s, bb, ct, yy, xx, cp, pixels=True), cp,
                       slot=rel[bb, ct], py=yy, px=xx)
        out["hr_tokens"] = hr.x
        out["typed"] = mix._typed(hr, trace[0].dtype)
        lx, (hx,) = mix.tail_multi(lr, [(hr, bb)], (trace, enc_out))
        out["tail_lr"], out["tail_hr"] = lx, hx
        out["pooled"] = hr.pooled(hx)
    return seed_state, {k: v.float().cpu() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    here = sys.path[0] if sys.path[0] else "."
    sys.path.insert(0, a.ref)
    unload()
    state, old = run()
    sys.path.remove(a.ref)
    unload()
    _, new = run(state)
    bad = 0
    for k in old:
        same = old[k].shape == new[k].shape and torch.equal(old[k], new[k])
        bad += not same
        print(f"{k:10s} {tuple(old[k].shape)} {'MATCH' if same else 'DIFFER'}")
    print("ALL MATCH" if not bad else f"{bad} DIFFER")


if __name__ == "__main__":
    main()
