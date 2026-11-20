"""Test-time check of select.min_pred on BioMassters (2026-11-16): never pick a window whose coarse
prediction stays below tau t/ha everywhere (predicted non-forest: left to the coarse pass). No
retraining; every arm in ONE process (bfloat16 differs across processes); val refit each arm.

Arms per round-1 MiSTR checkpoint:
  off          the run as trained (= its results row)
  tau / same   min_pred tau, q = the run's own (share of ELIGIBLE windows: fewer crops)
  tau / match  min_pred tau, q scaled by 1 / (eligible share on val): ~the off arm's window count,
               the budget moved onto predicted forest
Scores: rescore_bio.score (pooled RMSE as trained + the benchmark's per-chip non-zero RMSE), test
crops per sample, GMACs over the whole test split (train.test_cost). Off arm also reports how many
of its picks the mask would remove (picked_masked) and the eligible window share (eligible).

    python -m exp.mistr.eval_min_pred --taus 5 10 [--limit N] <run> [...]
-> results/biomassters/min_pred_swap.csv (resumable per run)
"""
from exp.common import olmo_bootstrap  # noqa: F401
import argparse  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from exp.mistr.diagnose_warmup import load_run, make_selector  # noqa: E402
from exp.mistr.rescore_bio import chip_index, score  # noqa: E402
from exp.mistr.train import test_cost, val_threshold  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402
from manyup.mistr.selection import CoarsePass  # noqa: E402

OUT = Path("results/biomassters/min_pred_swap.csv")


@torch.no_grad()
def masked_stats(model, sel, dl, tau, limit=0):
    """(share of windows eligible under tau, share of the CURRENT picks (sel as configured, no
    mask) that tau would remove)."""
    q = sel.cfg.percentage
    thr = sel.state.threshold(sel.state.tab_s, q)
    probe = replace(sel.cfg, min_pred=tau)
    q0, sel.cfg = sel.cfg, probe
    n = elig = picked = picked_masked = 0
    for i, batch in enumerate(dl):
        if limit and i >= limit:
            break
        ctx = CoarsePass.from_batch(model, batch)
        sel.cfg = q0
        u = sel.window_uncertainty(ctx)
        sel.cfg = probe
        m = sel.min_pred_mask(ctx)
        pick = (u >= thr) & (u >= 0)
        n += u.numel(); elig += (~m).sum().item()
        picked += pick.sum().item(); picked_masked += (pick & m).sum().item()
    sel.cfg = q0
    return elig / max(n, 1), picked_masked / max(picked, 1)


def one(name, taus, limit):
    cfg, task, model, st = load_run(name)
    bs = cfg.train.batch_size or task.batch_size[16]
    dl = {s: gpu_loader(task, s, bs, 8, False) for s in ("val", "test")}
    chip_of = chip_index(task, "test")
    b0 = next(iter(dl["val"]))
    sel = make_selector(task, cfg, model, (b0.ms, b0.ss), st)
    q0 = sel.cfg
    rows = []

    def run(arm, tau, c, extra):
        sel.cfg = c
        val_threshold(model, sel, dl["val"], limit)
        s = score(model, sel, dl["test"], chip_of) if not limit else {}
        g = test_cost(model, sel, dl["test"])["gmacs_test"] if not limit else float("nan")
        r = {"run": name, "arm": arm, "tau": tau, "percentage": c.percentage, **extra,
             **s, "gmacs_test": g}
        rows.append(r)
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in r.items() if k != "run"), flush=True)

    run("off", 0.0, q0, {})
    for tau in taus:
        sel.cfg = q0
        val_threshold(model, sel, dl["val"], limit)      # (the off threshold: which picks go)
        e_val, _ = masked_stats(model, sel, dl["val"], tau, limit)
        _, pm = masked_stats(model, sel, dl["test"], tau, limit)
        run("same", tau, replace(q0, min_pred=tau), {"eligible": e_val, "picked_masked": pm})
        run("match", tau, replace(q0, min_pred=tau, percentage=min(1.0, q0.percentage / e_val)),
            {"eligible": e_val, "picked_masked": pm})
    if not limit:
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    del model, sel, dl
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", nargs="+", type=float, default=[5.0, 10.0])
    ap.add_argument("--limit", type=int, default=0, help="batches per pass (smoke: no csv)")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    done = set(pd.read_csv(OUT).run) if OUT.exists() else set()
    for n in a.runs:
        if n in done:
            print(f"{n}: done, skipped", flush=True)
            continue
        one(n, a.taus, a.limit)
