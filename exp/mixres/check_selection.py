"""The window selector's alternative signals (select.quadrant where / when, the appendix's
selection comparisons) do what they say, on the reference models and batches of
exp.mixres.record_reference (MiSTR S16+S8 / S8+S4, seeded weights):

    where random / grid / oracle   exactly round(q x windows) windows per sample; oracle: no
                                   unpicked window has a higher coarse label loss than a picked one
    when attention / entropy /     each picked window gets the months of ONE used coarse step;
         oracle / random           entropy / oracle: the step of lowest window entropy / loss
    when all                       each picked window gets every present month
    time_extra 0.2                 ~1.2 steps per picked window (within 0.1)

    python -m exp.mixres.check_selection [--tasks pastis biomassters]

Not bit-exact ACROSS processes: bf16 matmuls land in one of two rounding states per process
(cuBLAS kernel choice, 2026-11-13), which flips near-tied window picks. To compare two code
versions, record and check in one process: exp.mixres.compare_with_tag.
"""
import argparse
import sys
from dataclasses import replace

import torch

from exp.common.tasks import TASKS
from exp.mixres.check_reference import translate
from exp.mixres.record_reference import OUT, to
from exp.mixres.train import val_threshold
from manyup.mixres.baselines import build_model
from manyup.mixres.config import RunConfig, from_dict
from manyup.mixres.selectors import (Context, WindowSelector, pixel_entropy, pixel_label_loss,
                                     season_maps)


def windows(plan):
    """{(b, py, px): set of month slots}."""
    out = {}
    for b, t, y, x in zip(plan.b.tolist(), plan.t.tolist(), plan.py.tolist(), plan.px.tolist()):
        out.setdefault((b, y, x), set()).add(t)
    return out


@torch.no_grad()
def check(task_name, arm, problems):
    ref = translate(torch.load(OUT / f"{task_name}_{arm}.pt", weights_only=False))
    base = from_dict(RunConfig, ref["config"])
    task = TASKS[task_name]
    model = build_model(task, base).cuda()
    model.load_state_dict(ref["model"])
    model.eval()
    b = to(torch.load(OUT / f"{task_name}_batches.pt", weights_only=False)[0], "cuda")
    ctx = Context.from_batch(model, b)
    season = ctx.season
    valid = ctx.valid
    cp = base.select.crop_px
    q0 = base.select.quadrant
    G = -(-64 // cp)

    def run(**kw):
        sel = WindowSelector(cp, replace(q0, **kw), base.model.lr_patch, model.device)
        if sel.cfg.where == "uncertainty":
            sel.state.load_state_dict(ref["selector"][0], strict=False)
            if sel.extra:
                val_threshold(model, sel, [b])
        return windows(sel(ctx).plan)

    seasons_of = lambda bb, months: {int(season[bb, t]) for t in months}       # noqa: E731
    for where in ("random", "grid", "oracle"):
        w = run(where=where)
        per = torch.zeros(ctx.B, dtype=torch.long)
        for (bb, _, _) in w:
            per[bb] += 1
        k = max(1, round(q0.q_s * G * G))
        if not bool((per == k).all()):
            problems.append(f"{task_name} {arm} where {where}: {per.tolist()[:6]}... windows, want {k}")
    # oracle: picked windows' loss >= every unpicked one (per sample)
    sel = WindowSelector(cp, replace(q0, where="oracle"), base.model.lr_patch, model.device)
    loss = sel.pool(pixel_label_loss(ctx.out0.logits.float(), ctx.target), cp)
    w = run(where="oracle")
    lo = sel.frame_lo(cp)
    for bb in range(ctx.B):
        picked = {((y + lo) // cp, (x + lo) // cp) for (b2, y, x) in w if b2 == bb}
        lv = loss[bb]
        pmin = min(float(lv[i, j]) for i, j in picked)
        rest = [float(lv[i, j]) for i in range(G) for j in range(G) if (i, j) not in picked]
        if rest and max(rest) > pmin + 1e-6:
            problems.append(f"{task_name} {arm} where oracle: sample {bb} skips a higher-loss window")
            break
    with torch.autocast("cuda", dtype=torch.bfloat16):     # (as the selector computes them)
        m = season_maps(model, ctx.out0.lr_F)
    m = m.float()
    ent = sel.pool(pixel_entropy(m), cp).view(ctx.B, ctx.NS, G, G)
    lss = sel.pool(pixel_label_loss(m, ctx.target.repeat_interleave(ctx.NS, 0)), cp).view(
        ctx.B, ctx.NS, G, G)
    for when in ("attention", "entropy", "oracle", "random", "all"):
        if when == "entropy" and task.kind != "classification":
            continue
        w = run(when=when)
        for (bb, y, x), months in w.items():
            s = seasons_of(bb, months)
            if when == "all":
                want = set(valid[bb].nonzero().flatten().tolist())
                if months != want:
                    problems.append(f"{task_name} {arm} when all: window misses months")
                    break
                continue
            if len(s) != 1:
                problems.append(f"{task_name} {arm} when {when}: {len(s)} steps in one window")
                break
            st = next(iter(s))
            if set(t for t in range(ctx.T) if valid[bb, t] and int(season[bb, t]) == st) != months:
                problems.append(f"{task_name} {arm} when {when}: not all months of the step")
                break
            if when in ("entropy", "oracle"):
                i, j = (y + lo) // cp, (x + lo) // cp
                sc = (ent if when == "entropy" else lss)[bb, :, i, j]
                used = ctx.used[bb]
                best = int(sc.masked_fill(~used, float("inf")).argmin())
                if best != st and float(sc[best]) < float(sc[st]) - 1e-6:
                    problems.append(f"{task_name} {arm} when {when}: not the lowest step "
                                    f"(window {bb},{i},{j}: picked {st} {float(sc[st]):.5f}, "
                                    f"lowest {best} {float(sc[best]):.5f}, used {used.tolist()})")
                    break
    w = run(time_extra=0.2)
    steps = sum(len(seasons_of(bb, mo)) for (bb, _, _), mo in w.items()) / max(len(w), 1)
    if abs(steps - 1.2) > 0.1:
        problems.append(f"{task_name} {arm} time_extra 0.2: {steps:.2f} steps per window")
    print(f"  {task_name:13s} {arm:12s} checked (time_extra 0.2: {steps:.2f} steps/window)",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["pastis", "biomassters"])
    a = ap.parse_args()
    problems = []
    for t in a.tasks:
        for arm in ("mistr_s16c8", "mistr_s8c4"):
            check(t, arm, problems)
    print("\n".join(problems) if problems else "ALL OK")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
