"""BioMassters: last-2-blocks fine-tuning (train.tune_last=2) vs full fine-tuning, 20 ep, seed 0
(2026-11-15). Test RMSE vs GMACs/sample; fixed curves + MiSTR S1T (one-season oracle warm-up +
coarse/fine losses) at q.25. Understanding figure -> figures/bio_tl2.png

    python -m exp.viz.bio_tl2
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from exp.viz.round1_main import with_test_cost  # noqa: E402

FULL_FIXED = ["6c573848", "5f4e010c", "1ec4c40f", "230bd4ee", "7add2b7d", "a721d79a",
              "5ba1844e", "f90a970b"]       # 20-ep S16-S6 Tsea + S8/S6 Tmon (round 1)
FULL_MISTR = ["b3cbb025", "0921555a"]       # S1T, full FT
SEA = ["16", "14", "12", "10", "8", "6"]


def main():
    d = with_test_cost(pd.read_csv("results/biomassters/mistr.csv")
                       .drop_duplicates("run", keep="last"), "biomassters")   # test-split GMACs
    h = d.run.str.extract(r"_([0-9a-f]{8})$")[0]
    fixed_tl2 = d[d.run.str.match(r"fixed_biomassters_S(\d+)T(sea|mon)_tl2_ep20_seed0_")
                  & d.run.str.extract(r"S(\d+)T(sea|mon)").apply(
                      lambda r: (r[1] == "sea" and r[0] in SEA) or (r[1] == "mon" and r[0] in "86"),
                      axis=1)]
    mistr_tl2 = d[d.run.str.match(r"mistr_biomassters_.*_wselect10_lc1_lf1_tl2_ep20_seed0_")]
    fixed_full, mistr_full = d[h.isin(FULL_FIXED)], d[h.isin(FULL_MISTR)]

    blue, grey = "#2a6fdb", "#8a8f98"
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    for df, mistr, c, lab in ((fixed_full, mistr_full, grey, "full fine-tuning"),
                              (fixed_tl2, mistr_tl2, blue, "last 2 blocks")):
        f = df.sort_values("gmacs")
        ax.plot(f.gmacs, f.test_primary, "-o", color=c, lw=2, ms=5, label=f"fixed, {lab}")
        for _, r in f.iterrows():
            ax.annotate(r.run.split("_")[2], (r.gmacs, r.test_primary), xytext=(4, 4),
                        textcoords="offset points", fontsize=6.5, color=c)
        ax.plot(mistr.gmacs, mistr.test_primary, "*", color=c, ms=14, mec="white", mew=1,
                ls="none", label=f"MiSTR, {lab}")
        for _, r in mistr.iterrows():
            pair = "S16+S8" if "S16Tsea+S8" in r.run else "S12+S6"
            ax.annotate(f"{pair} {r.test_primary:.2f}", (r.gmacs, r.test_primary),
                        xytext=(-6, -12) if c == grey else (9, -3), textcoords="offset points",
                        fontsize=7, color=c, ha="right" if c == grey else "left")
    ax.set_xscale("log")
    ax.set_xlabel("GMACs / sample on the test split (log)")
    ax.set_ylabel("test RMSE (lower is better)")
    ax.set_title("BioMassters, 20 ep, seed 0, q.25: last-2-blocks vs full fine-tuning",
                 fontsize=9)
    ax.grid(alpha=.25, lw=.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig("figures/bio_tl2.png")
    print("figures/bio_tl2.png", len(fixed_tl2), "tl2 fixed points")


if __name__ == "__main__":
    main()
