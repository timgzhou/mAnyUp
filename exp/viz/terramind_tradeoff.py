"""MiSTR on TerraMind-1.0-tiny (PASTIS, test mIoU vs whole-test GMACs), in the style of fig 03
(exp.viz.datasets_tradeoff): the fixed-resolution TerraMind models (seasonal dashed open squares,
monthly solid diamonds) and MiSTR as stars, one colour per resolution pair. One panel per
variant of how the per-image crops attend:

    own season      crops read their own season's coarse tokens (terramind_tiny, round 1)
    + neighbour     + the adjacent season on the month's side (terramind_tiny_ctxnb)
    all seasons     every season's coarse tokens (terramind_tiny_ctxall)
    joint           one sequence over all steps (terramind_tiny_joint): its own fixed S8 points
                    in ink, the per-step fixed models faded
    space only      seasons: crops cut from the season composite (model.crop_time season,
                    S16Tsea+S8Tsea / S8Tsea+S4Tsea); months: 12 monthly coarse steps, crops from
                    the top-attended month (model.coarse_time month, S16Tmon+S8Tmon / S8Tmon+S4Tmon)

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
                  r"_(?P<bb>terramind_tiny(?:_\w+?)?)_ep100_seed0_[0-9a-f]{8}$")
PANELS = [   # title, backbone, crop time
    ("own season", "terramind_tiny", "mon"),
    ("+ neighbour season", "terramind_tiny_ctxnb", "mon"),
    ("all seasons", "terramind_tiny_ctxall", "mon"),
    ("joint attention", "terramind_tiny_joint", "mon"),
    ("space only, season series", "terramind_tiny", "sea"),
    ("space only, month series", "terramind_tiny", "mon", "mon"),
]


def load() -> pd.DataFrame:
    d = pd.read_csv("results/pastis/mistr.csv")
    c = pd.read_csv("results/pastis/test_cost.csv").drop_duplicates("run", keep="last")
    d = d.drop_duplicates("run", keep="last").merge(c[["run", "gmacs_test"]], on="run",
                                                     how="left", suffixes=("_row", ""))
    m = d.run.str.extract(NAME)
    d = pd.concat([d, m], axis=1).dropna(subset=["kind"])
    d["x"] = d["gmacs_test"]
    d["ps"], d["q"] = d.ps.astype(int), d.q.astype(float)
    return d[d.x.notna()]


def draw_fixed(ax, d, bb, alpha):
    for fam in ("sea", "mon"):
        f = d[(d.kind == "fixed") & (d.bb == bb) & (d.t == fam)].sort_values("x")
        if f.empty:
            continue
        ls, mk, filled, _ = FAM[fam]
        ax.plot(f.x, f.test_primary, ls + mk, color=rp.INK, lw=1.2, ms=7, alpha=alpha,
                mfc=rp.INK if filled else rp.SURFACE, mec=rp.INK, mew=1.4, zorder=3)
        if alpha < 0.5:
            continue
        for _, r in f.iterrows():
            up = fam == "mon"
            ax.annotate(rf"$S_{{{r.ps}}}T_{{{fam}}}$", (r.x, r.test_primary),
                        xytext=(0, 7 if up else -7), textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=8.5, zorder=5)


def panel(ax, d, title, bb, ct, t="sea"):
    joint = bb.endswith("_joint")
    if joint:   # (its own fixed points in ink, the per-step curve faded behind them)
        draw_fixed(ax, d, "terramind_tiny", 0.25)
    draw_fixed(ax, d, bb if joint else "terramind_tiny", 0.75)
    ref = d[(d.kind == "mistr") & (d.bb == "terramind_tiny") & (d.ct == "mon") & (d.t == "sea")]
    if bb != "terramind_tiny" or ct != "mon" or t != "sea":   # (round 1, own season, faded for reference)
        for (ps, cp), g in ref.groupby(["ps", "cp"]):
            g = g.sort_values("x")
            col = PAIR_COL.get((ps, f"c{cp}"), rp.INK)
            ax.plot(g.x, g.test_primary, "-*", color=col, lw=1.6, ms=10, alpha=0.3, zorder=4)
    ours = d[(d.kind == "mistr") & (d.bb == bb) & (d.ct == ct) & (d.t == t)]
    for (ps, cp), g in ours.groupby(["ps", "cp"]):
        g = g.sort_values("x")
        col = PAIR_COL.get((ps, f"c{cp}"), rp.INK)
        ax.plot(g.x, g.test_primary, "-*", color=col, lw=2.4, ms=13, mec=col, mew=1.2,
                zorder=6, label=rf"$S_{{{ps}}}T_{{{t}}}+S_{{{cp}}}T_{{{ct}}}$")
        for _, r in g.iterrows():
            ax.annotate(f"q{r.q:g}", (r.x, r.test_primary), xytext=(6, -2),
                        textcoords="offset points", fontsize=7.5, color=rp.MUTED, zorder=7)
    if ours.empty:
        ax.text(0.5, 0.5, "runs pending", transform=ax.transAxes, ha="center",
                color=rp.MUTED, fontsize=11)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, color=rp.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.set_xlabel("GMACs per sample, test (log scale)")
    if not ours.empty:
        ax.legend(loc="lower right", frameon=False, fontsize=9)


def main():
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    d = load()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(5 * len(PANELS), 5.2),
                             facecolor=rp.SURFACE, sharey=True, sharex=True)
    for ax, spec in zip(axes, PANELS):
        ax.set_facecolor(rp.SURFACE)
        panel(ax, d, *spec)
    axes[0].set_ylabel("PASTIS test mIoU")
    axes[0].set_xlim(0.5, 30)
    h = [plt.Line2D([], [], color=rp.INK, marker=FAM[f][1], ls=FAM[f][0], ms=7, lw=1.2,
                    mfc=rp.INK if FAM[f][2] else rp.SURFACE, alpha=0.75) for f in ("sea", "mon")]
    h.append(plt.Line2D([], [], color=rp.MUTED, marker="*", ms=10, lw=1.6, alpha=0.3))
    fig.legend(h, [FAM[f][3].replace("fixed resolution", "fixed TerraMind")
                   for f in ("sea", "mon")] + ["MiSTR own season (first panel), for reference"],
               loc="lower center", ncol=3, frameon=False)
    fig.suptitle("MiSTR on TerraMind-1.0-tiny (per-step attention), PASTIS, 1 seed",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(OUT, dpi=150, facecolor=rp.SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
