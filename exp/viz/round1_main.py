"""Fig 03 (the paper's main result) drawn from round 1 ONLY (the cleaned-up code, 2026-11-13 on):
exp.viz.datasets_tradeoff's paper layout and style, its data functions swapped for ones reading
results/<task>/mistr.csv (fixed_* and mistr_* runs; no legacy rows mixed in).

    python -m exp.viz.round1_main  -> figures/round1_main.png

A preview (PNG), not the paper PDF: figures/paper/03_MiSTR-result.pdf is left untouched.
Seed 0 so far: means over whatever seeds have landed.
"""
from pathlib import Path

import pandas as pd

from exp.viz import datasets_tradeoff as dt

TIME = {"season": "sea", "month": "mon"}


def rows(task):
    p = Path(f"results/{task}/mistr.csv")
    if not p.exists():
        return pd.DataFrame(columns=["run"])
    d = pd.read_csv(p, low_memory=False)
    if "eval_percentage" in d:
        d = d[d.eval_percentage.isna()]
    return d.drop_duplicates("run", keep="last")


def fixed(task, d):
    """[(family, patch, GMACs, metric)], mean over seeds."""
    f = d[d.run.str.startswith("fixed_")]
    out = []
    for (t, ps), g in f.groupby(["model.coarse_time", "model.coarse_patch"]):
        if int(ps) in dt.DROP_FIXED.get(task, ()):
            continue
        out.append((TIME[t], int(ps), g.gmacs.mean(), g.test_primary.mean()))
    return out


def mistr(d, task, ps, geo, base):
    """(GMACs at the test crop count, metric) per q_s of MiSTR at (season patch, crop geo)."""
    m = d[d.run.str.startswith("mistr_") & (d["model.coarse_patch"] == ps)]
    fp = m["model.fine_patch"].fillna(0).astype(int)
    w = m["model.window_px"].astype(int)
    g = m[pd.Series([(f"c{a}p{b}" if b else f"c{a}") == geo for a, b in zip(w, fp)],
                     index=m.index, dtype=bool)]
    pts = []
    for _, r in g.groupby(g.run.str.extract(r"_q([\d.]+)_")[0]):
        pts.append((sum(dt.test_cost(x, base) for _, x in r.iterrows()) / len(r),
                    r.test_primary.mean()))
    return sorted(pts)


def ours(d, task, ps, keep, base=None):
    return mistr(d, task, ps, f"c{ps // 2}", base) if keep == "one" else []


def sched_pair(d, task, ps, geo, base=None):
    return mistr(d, task, ps, geo, base)


def main():
    dt.rows, dt.fixed, dt.ours, dt.sched_pair = rows, fixed, ours, sched_pair
    dt.XT = "-xhr"     # (the paper's layout: one colour per resolution pair, no controls)
    dt.draw_paper("seg", out="figures/round1_main.png")


if __name__ == "__main__":
    main()
