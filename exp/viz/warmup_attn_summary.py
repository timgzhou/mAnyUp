"""Warm-up arms (oracle / none / random) x fine->coarse attention, from mech_probe CSVs.

    python -m exp.viz.warmup_attn_summary

Runs: the 2026-11-12 stage-1 ablation (mxab A oracle = joint label-oracle warm-up, B none = one-way
from epoch 0, C random = joint random-window warm-up), PASTIS + PLANTEUR, S16+S8 + S8+S4, q 1/4,
seeds 0 1; probe jobs scripts/slurm/mech_probe_warmup.sh. Mass = fine queries' mean attention mass
(over blocks x heads); share = the group's share of the keys (uniform attention).
"""
import re

import pandas as pd

RX = re.compile(r"mixres_(\w+?)_ps(16|8)_quadg-skip-qs0\.25-qt0\.5-hhone-crop-score-xhr-nht-npr-ch"
                r"(-s1o50rnd|-s1o50)?_n0_c[48]_seed([01])_[0-9a-f]{8}$")
ARM = {None: "none", "-s1o50": "oracle", "-s1o50rnd": "random"}
LR = ["lr_season_loc", "lr_season_far", "lr_other_loc", "lr_other_far"]
LOC = ["lr_season_loc", "lr_other_loc"]


def rows():
    out = []
    for task in ("pastis", "planteur"):
        A = pd.read_csv(f"results/{task}/mech_attn.csv")
        D = pd.read_csv(f"results/{task}/mech_decoder.csv")
        for run, a in A[A.run.str.match(RX)].groupby("run"):
            m = RX.match(run)
            key = dict(task=task, pair="S16+S8" if m[2] == "16" else "S8+S4", arm=ARM[m[3]],
                       seed=int(m[4]))
            a = a.drop_duplicates(["layer", "head", "group"], keep="last")
            a = a[a["head"] >= 0]
            g = a.groupby("group")[["mass", "key_share"]].mean()
            lr = g.loc[LR]
            pb = a[a.group.isin(LR)].groupby(["layer", "head"]).mass.sum().groupby("layer").mean()
            d = D[D.run == run].drop_duplicates(["ablation", "stat"], keep="last")
            d = d.set_index(["ablation", "stat"]).value
            v = lambda ab, st: d.get((ab, st), float("nan"))  # noqa: E731
            out.append({**key,
                        "lr_mass": lr.mass.sum(), "lr_share": lr.key_share.sum(),
                        "lr_ratio": lr.mass.sum() / lr.key_share.sum(),
                        "lr_this_sea": lr.mass[LR[:2]].sum(), "lr_other_sea": lr.mass[LR[2:]].sum(),
                        "lr_local": lr.mass[LOC].sum(),
                        "lr_local_ratio": lr.mass[LOC].sum() / lr.key_share[LOC].sum(),
                        "lr_first": pb.iloc[0], "lr_last": pb.iloc[-1],
                        "own_crop": g.mass[["self", "crop"]].sum(),
                        "miou": v("none", "test_miou"), "coarse": v("coarse_pass", "test_miou"),
                        "no_lr_drop": v("none", "test_miou") - v("no_lr", "test_miou"),
                        "own_only_drop": v("none", "test_miou") - v("own_crop_only", "test_miou"),
                        "w": v("none", "w_mean")})
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = rows()
    pd.set_option("display.width", 250)
    cols = [c for c in df.columns if c not in ("task", "pair", "arm", "seed")]
    print(df.sort_values(["task", "pair", "arm", "seed"]).round(3).to_string(index=False))
    print()
    print(df.groupby(["task", "pair", "arm"], sort=False)[cols].mean().round(3).to_string())
