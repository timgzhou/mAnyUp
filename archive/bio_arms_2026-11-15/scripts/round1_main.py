"""Fig 03 (the paper's main result) drawn from round 1 ONLY (the cleaned-up code, 2026-11-13 on):
exp.viz.datasets_tradeoff's paper layout and style, its data functions swapped for ones reading
results/<task>/mistr.csv (fixed_* and mistr_* runs; no legacy rows mixed in).

    python -m exp.viz.round1_main  -> figures/round1_main.png (BioMassters at its newest training:
        rows_bio_latest; --round1 -> figures/round1_main_r1only.png, round 1 everywhere)
    python -m exp.viz.round1_main --bio_init  -> figures/round1_main_bio_sim.png (BioMassters: fixed-init MiSTR)
    python -m exp.viz.round1_main --paper     -> figures/paper/03_MiSTR-result.pdf (= --bio_init, PDF)

--paper writes the paper PDF (2026-11-15: the main result figure until the init60 swap).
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
    if "model.backbone" in d:          # (the tiny round only: base runs are their own figure)
        d = d[d["model.backbone"].fillna("tiny") == "tiny"]
    return with_test_cost(round1_only(d.drop_duplicates("run", keep="last")), task)


ROUND1 = (r"^(mistr_[a-z_]+_S\d+Tsea\+S\d+Tmon(-w\d+)?_q[\d.]+_woracle\d+_ep\d+"
          r"|fixed_[a-z_]+_S\d+T(sea|mon)_ep\d+)_seed\d+_[0-9a-f]+$")


def round1_only(d: pd.DataFrame) -> pd.DataFrame:
    """fixed_ / mistr_ rows of round 1 only: the plain configurations at the default lr. Out:
    other experiments sharing the csv (lr sweeps, _warm_ continuations, space-only S..Tsea crops,
    when-* selectors, ...). Baselines (apt_, tldr_, upsample_) pass through."""
    fm = d.run.str.match("(fixed|mistr)_")
    ok = d.run.str.match(ROUND1)
    if "train.lr" in d:
        ok &= d["train.lr"].fillna(1e-3) == 1e-3
    return d[~fm | ok]


def with_test_cost(d: pd.DataFrame, task: str) -> pd.DataFrame:
    """gmacs -> the cost over the whole test split where measured (train.py's gmacs_test, or
    exp.mistr.measure_test_cost's results/<task>/test_cost.csv); cost_on_test marks those rows
    (the rest keep the 4-val-batch trace, MiSTR's corrected by dt.test_cost)."""
    f = Path(f"results/{task}/test_cost.csv")
    t = d.gmacs_test if "gmacs_test" in d else pd.Series(float("nan"), index=d.index)
    if f.exists():
        m = pd.read_csv(f).drop_duplicates("run", keep="last").set_index("run").gmacs_test
        t = t.fillna(d.run.map(m))
    has = t.notna()
    return d.assign(gmacs_trace=d.gmacs, gmacs=t.where(has, d.gmacs), cost_on_test=has)


def mistr_cost(r, d) -> float:
    """A MiSTR run's cost on test: measured when it was (cost_on_test); else the crop-free pass
    (the fixed seasonal model at that patch: on test if measured) + the traced cost per crop x the
    test crops -- per crop from the TRACE's own crop-free pass, so val and test never mix."""
    if r.cost_on_test:
        return r.gmacs
    f = d[d.run.str.startswith("fixed_") & (d["model.coarse_time"] == "season")
          & (d["model.coarse_patch"] == r["model.coarse_patch"])]
    cc, tc = r.compute_crops_per_sample, r.test_crops_per_sample
    if not len(f) or not cc or pd.isna(cc) or pd.isna(tc):
        return r.gmacs
    return f.gmacs.mean() + (r.gmacs - f.gmacs_trace.mean()) / cc * tc


def fixed(task, d):
    """[(family, patch, GMACs, metric)], mean over seeds."""
    f = d[d.run.str.startswith("fixed_")]
    out = []
    for (t, ps), g in f.groupby(["model.coarse_time", "model.coarse_patch"]):
        # (no DROP_FIXED here: round 1's YieldSAT S4Tsea, 1.351 at ~34 GMACs, is level with the
        # monthly curve, not dominated -- kept on the user's call, 2026-11-14)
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
        pts.append((sum(mistr_cost(x, d) for _, x in r.iterrows()) / len(r),
                    r.test_primary.mean()))
    return sorted(pts)


def ours(d, task, ps, keep, base=None):
    return mistr(d, task, ps, f"c{ps // 2}", base) if keep == "one" else []


def sched_pair(d, task, ps, geo, base=None):
    return mistr(d, task, ps, geo, base)


BIO_INIT_BASE = r"^fixed_biomassters_S\d+Tsea_ep20_seed0_[0-9a-f]+$"


def rows_bio_init(task):
    """rows(), BioMassters' MiSTR swapped for the fixed-init runs (2026-11-14): each pair's MiSTR
    initialized from round 1's fixed S{c}Tsea (20 ep) and trained 20 more (`_warm_ep20_`); the
    fixed curves stay round 1's 20-epoch models. A stand-in (user, 2026-11-15) for the init60
    round (MiSTR from the 60-ep fixed + 40 ep, logs/launch_bio_init60.sh) until it lands."""
    d = rows(task)
    if task != "biomassters":
        return d
    full = pd.read_csv("results/biomassters/mistr.csv", low_memory=False).drop_duplicates(
        "run", keep="last")
    w = full[full.run.str.match(r"^mistr_biomassters_.*_warm_ep20_seed0_")
             & full["train.init_from"].fillna("").str.match(BIO_INIT_BASE)]
    return pd.concat([d[~d.run.str.startswith("mistr_")], with_test_cost(w, task)],
                     ignore_index=True)


def rows_bio_latest(task):
    """rows(), BioMassters at its newest training (2026-11-15): every fixed model at its most-
    trained checkpoint (round 1 = 20 ep, +20 continuations = 40 / 60, the init60 controls = 100:
    seasonal S16-6 100, S4Tsea + monthly 60) and MiSTR = the init60 runs (60-ep fixed S{c}Tsea +
    40 ep, `_warm_ep40_`) that have landed; pairs not landed yet are left out."""
    d = rows(task)
    if task != "biomassters":
        return d
    full = pd.read_csv("results/biomassters/mistr.csv", low_memory=False).drop_duplicates(
        "run", keep="last")
    if "eval_percentage" in full:
        full = full[full.eval_percentage.isna()]
    ep = {r: 20 for r in d.run if r.startswith("fixed_")}
    fx = full[full.run.str.match(r"^fixed_biomassters_S\d+T(sea|mon)_warm_ep(20|40)_seed0_")]
    for _ in range(3):                      # (chains: each continuation adds its epochs to its init)
        for _, r in fx.iterrows():
            if r["train.init_from"] in ep:
                ep[r.run] = ep[r["train.init_from"]] + int(r["train.epochs"])
    fx = with_test_cost(full[full.run.isin(ep)], task).assign(_ep=lambda x: x.run.map(ep))
    fx = (fx.sort_values("_ep").groupby(["model.coarse_time", "model.coarse_patch"]).tail(1)
          .drop(columns="_ep"))
    m = full[full.run.str.match(r"^mistr_biomassters_.*_warm_ep40_seed0_")]
    return pd.concat([d[~d.run.str.startswith(("fixed_", "mistr_"))], fx,
                      with_test_cost(m, task)], ignore_index=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bio_init", action="store_true",
                    help="BioMassters MiSTR = fixed-init runs (rows_bio_init)")
    ap.add_argument("--paper", action="store_true",
                    help="-> figures/paper/03_MiSTR-result.pdf (implies --bio_init, 2026-11-15)")
    ap.add_argument("--round1", action="store_true",
                    help="round 1 only (BioMassters too: 20-ep fixed, MiSTR from OlmoEarth)")
    a = ap.parse_args()
    bio = a.bio_init or a.paper
    dt.rows = rows_bio_init if bio else rows if a.round1 else rows_bio_latest
    dt.fixed, dt.ours, dt.sched_pair = fixed, ours, sched_pair
    dt.XT = "-xhr"     # (the paper's layout: one colour per resolution pair, no controls)
    out = ("figures/paper/03_MiSTR-result.pdf" if a.paper
           else "figures/round1_main_bio_sim.png" if bio
           else "figures/round1_main_r1only.png" if a.round1 else "figures/round1_main.png")
    dt.draw_paper("seg", out=out)


if __name__ == "__main__":
    main()
