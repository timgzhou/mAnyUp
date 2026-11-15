"""Test-time swap of a trained MiSTR run's time scorer (select.when), no retraining: the same
weights evaluated on test with each scorer, the space threshold refit on val each time. The
two-step scorers (attention2 / disagree / anchor) re-encode two coarse steps per picked window,
so they run at 3/8 and 1/2 of the window share, against one-step attention at 1/2 .. 3/2 x q.

    python -m exp.mistr.eval_time_scorer [--limit N] <run name> [...]
Joint scorers (jattn / jent / jpair: one threshold over all (window, step) pairs): --arms.
-> results/<task>/time_scorer_swap.csv (one row per run x arm)
"""
from exp.common import olmo_bootstrap  # noqa: F401
import argparse  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import evaluate, measure_compute, set_attn, val_threshold  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import load  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402

# (when, window share as a multiple of the run's q)
# (the crops do not halve exactly: steps differ in present months; compare against the
# attention curve at matched test crops / GMACs)
ARMS = ([("attention", f) for f in (0.5, 0.75, 1, 1.5)] + [("random", 1), ("oracle", 1)]
        + [(w, f) for w in ("attention2", "disagree", "anchor") for f in (0.375, 0.5)])


def one(name, limit, arms=ARMS):
    ck = torch.load(f"checkpoints/{name}.pt", map_location="cpu", weights_only=False)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(ck["config"], f)
    cfg = load(f.name)
    task = TASKS[cfg.task]
    model = build_model(task, cfg).cuda()
    bs = cfg.train.batch_size or task.batch_size[16]
    dl = {s: gpu_loader(task, s, bs, 8, False) for s in ("val", "test")}
    b0 = next(iter(dl["val"]))
    sel = build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    model.load_state_dict(ck["model"])
    nn.ModuleList(sel.modules()).load_state_dict(ck["selector"])
    set_attn(model, cfg.model.attention)
    q0 = sel.cfg
    rows = []
    for when, f in arms:
        if when == "jent" and task.kind != "classification":
            continue
        sel.cfg = replace(q0, when=when, percentage=q0.percentage * f)
        val_threshold(model, sel, dl["val"], limit)
        t, crops = evaluate(model, sel, task, dl["test"], limit)
        g = measure_compute(model, sel, dl["test"], 8)["gmacs"]
        r = {"run": name, "task": cfg.task, "when": when, "share": f,
             "percentage": q0.percentage * f, "crops_per_sample": round(crops, 1),
             "gmacs_8batches": g, **{f"test_{k}": round(float(v), 5) for k, v in t.items()}}
        print(f"{name} | {when:10s} q x{f:<4g} | crops {crops:7.1f} | {g:6.2f} GMACs | "
              + " ".join(f"{k} {float(t[k]):.4f}" for k in ("primary", "biou", "rmse") if k in t),
              flush=True)
        rows.append(r)
    out = Path(f"results/{cfg.task}/time_scorer_swap.csv")
    d = pd.DataFrame(rows)
    d.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default="", help="when:share,... (default: ARMS)")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for n in a.runs:
        one(n, a.limit, [(w, float(f)) for w, f in (x.split(":") for x in a.arms.split(","))]
            if a.arms else ARMS)
