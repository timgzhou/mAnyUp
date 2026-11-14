"""MiSTR on TerraMind-1.0-tiny, space-only selection (PASTIS, test mIoU vs whole-test GMACs), in
the style of fig 03 (exp.viz.datasets_tradeoff): MiSTR as stars, one colour per resolution pair,
against the fixed-resolution TerraMind models of the same series only:

    season series   coarse tokens + crops from the season composites (model.crop_time season,
                    S16Tsea+S8Tsea / S8Tsea+S4Tsea) vs fixed S_pT_sea (dashed open squares)
    month series    12 monthly coarse steps, crops from the top-attended month
                    (model.coarse_time month, S16Tmon+S8Tmon / S8Tmon+S4Tmon) vs fixed S_pT_mon
                    (solid diamonds)

    python -m exp.viz.terramind_tradeoff      -> figures/terramind_tradeoff.png
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

from exp.viz import res_pairs_tradeoff as rp  # noqa: E402
from exp.viz.datasets_tradeoff import FAM, PAIR_COL  # noqa: E402

OUT = Path("figures/terramind_tradeoff.png")
NAME = re.compile(r"^(?P<kind>fixed|mistr)_pastis_S(?P<ps>\d+)T(?P<t>sea|mon)"
                  r"(?:\+S(?P<cp>\d+)T(?P<ct>sea|mon)_q(?P<q>[\d.]+)_woracle50)?"
                  r"_terramind_tiny_ep100_seed0_[0-9a-f]{8}$")
PANELS = [("season series", "sea"), ("month series", "mon")]   # title, T of every token


def load() -> pd.DataFrame:
    d = pd.read_csv("results/pastis/mistr.csv").drop_duplicates("run", keep="last")
    c = pd.read_csv("results/pastis/test_cost.csv").drop_duplicates("run", keep="last")
    d = d.merge(c[["run", "gmacs_test"]], on="run", how="left", suffixes=("_row", ""))
    d = pd.concat([d, d.run.str.extract(NAME)], axis=1).dropna(subset=["kind"])
    d["x"], d["ps"], d["q"] = d.gmacs_test, d.ps.astype(int), d.q.astype(float)
    return d[d.x.notna()]


def panel(ax, d, title, t):
    f = d[(d.kind == "fixed") & (d.t == t)].sort_values("x")
    ls, mk, filled, label = FAM[t]
    ax.plot(f.x, f.test_primary, ls + mk, color=rp.INK, lw=1.2, ms=7, alpha=0.75,
            mfc=rp.INK if filled else rp.SURFACE, mec=rp.INK, mew=1.4, zorder=3,
            label=label.replace("fixed resolution", "fixed TerraMind"))
    for _, r in f.iterrows():
        ax.annotate(rf"$S_{{{r.ps}}}T_{{{t}}}$", (r.x, r.test_primary), xytext=(4, -4),
                    textcoords="offset points", ha="left", va="top", fontsize=8.5, zorder=5)
    ours = d[(d.kind == "mistr") & (d.t == t) & (d.ct == t)]
    for (ps, cp), g in ours.groupby(["ps", "cp"]):
        g = g.sort_values("x")
        col = PAIR_COL.get((ps, f"c{cp}"), rp.INK)
        ax.plot(g.x, g.test_primary, "-*", color=col, lw=2.4, ms=13, mec=col, mew=1.2,
                zorder=6, label=rf"MiSTR $S_{{{ps}}}T_{{{t}}}+S_{{{cp}}}T_{{{t}}}$")
        for _, r in g.iterrows():
            ax.annotate(f"q{r.q:g}", (r.x, r.test_primary), xytext=(-6, 4),
                        textcoords="offset points", ha="right", fontsize=7.5, color=rp.MUTED,
                        zorder=7)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, color=rp.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.set_xlabel("GMACs per sample, test (log scale)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)


def main():
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    d = load()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 5.2), facecolor=rp.SURFACE,
                             sharey=True)
    for ax, spec in zip(axes, PANELS):
        ax.set_facecolor(rp.SURFACE)
        panel(ax, d, *spec)
    axes[0].set_ylabel("PASTIS test mIoU")
    fig.suptitle("MiSTR on TerraMind-1.0-tiny, space-only selection, PASTIS, 1 seed",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=150, facecolor=rp.SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
