"""MiSTR on TerraMind-1.0-tiny, space-only selection (PASTIS, test mIoU vs whole-test GMACs), in
the style of fig 03 (exp.viz.datasets_tradeoff): MiSTR as stars, one colour per resolution pair,
against the fixed-resolution TerraMind models of the same series only:

    season series   coarse tokens + crops from the season composites (model.crop_time season,
                    S16Tsea+S8Tsea / S8Tsea+S4Tsea) vs fixed S_pT_sea (dashed open squares)
    month series    12 monthly coarse steps, crops from the top-attended month
                    (model.coarse_time month, S16Tmon+S8Tmon / S8Tmon+S4Tmon) vs fixed S_pT_mon
                    (solid diamonds)

    python -m exp.viz.terramind_tradeoff          -> figures/terramind_tradeoff.png
    python -m exp.viz.terramind_tradeoff paper    -> figures/paper/15_TerraMind-MiSTR.pdf (the
                                                     appendix figure: fig 03's fonts and sizes)
"""
import sys
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from exp.viz import res_pairs_tradeoff as rp  # noqa: E402
from exp.viz.datasets_tradeoff import FAM, PAIR_COL  # noqa: E402

S4S2_COL = plt.get_cmap("Set2").colors[6]   # (S4+S2: not in fig 03; the palette's next colour)

OUT = Path("figures/terramind_tradeoff.png")
PAPER_OUT = Path("figures/paper/15_TerraMind-MiSTR.pdf")
K, LABEL_PT = 1.0, None     # marker / line scale, point label size (the paper figure: smaller)
STAR = 13                   # MiSTR star size before K (the paper figure: smaller, the gap to
#                             the fixed curve stays visible)
NAME = re.compile(r"^(?P<kind>fixed|mistr)_(?P<tk>[a-z_]+?)_S(?P<ps>\d+)T(?P<t>sea|mon)"
                  r"(?:\+S(?P<cp>\d+)T(?P<ct>sea|mon)(?:-w(?P<w>\d+))?_q(?P<q>[\d.]+)_woracle\d+)?"
                  r"_terramind_tiny_ep\d+_seed0_[0-9a-f]{8}$")
PANELS = [   # task, title, T of every token, metric, lower is better
    ("pastis", "PASTIS, season series", "sea", "mIoU", False),
    # (PASTIS month series dropped from the figure 2026-11-14: it repeats the season panel, and
    # the other datasets have no month runs; its runs stay in results/pastis/mistr.csv)
    ("planteur", "PLANTEUR, season series", "sea", "mIoU", False),
    ("biomassters", "BioMassters, season series", "sea", "RMSE", True),
    ("yieldsat_raw", "YieldSAT, season series", "sea", "RMSE", True),
]


def load(task) -> pd.DataFrame:
    d = pd.read_csv(f"results/{task}/mistr.csv", low_memory=False).drop_duplicates("run", keep="last")
    c = pd.read_csv(f"results/{task}/test_cost.csv").drop_duplicates("run", keep="last")
    d = d.merge(c[["run", "gmacs_test"]], on="run", how="left", suffixes=("_row", ""))
    d = pd.concat([d, d.run.str.extract(NAME)], axis=1).dropna(subset=["kind"])
    d["x"], d["ps"], d["q"] = d.gmacs_test, d.ps.astype(int), d.q.astype(float)
    return d[d.x.notna()]


def panel(ax, task, title, t, metric, lower):
    d = load(task)
    f = d[(d.kind == "fixed") & (d.t == t)].sort_values("x")
    ls, mk, filled, label = FAM[t]
    ax.plot(f.x, f.test_primary, ls + mk, color=rp.INK, lw=1.2 * K, ms=7 * K, alpha=0.75,
            mfc=rp.INK if filled else rp.SURFACE, mec=rp.INK, mew=1.4 * K, zorder=3,
            label=label.replace("fixed resolution", "fixed TerraMind"))
    ends = (f.ps.max(), f.ps.min())
    for _, r in f.iterrows():
        if LABEL_PT and r.ps not in ends:     # (paper: the two ends named, as fig 03)
            continue
        ax.annotate(rf"$S_{{{r.ps}}}T_{{{t}}}$", (r.x, r.test_primary), xytext=(4 * K, -4 * K),
                    textcoords="offset points", ha="left", va="top",
                    fontsize=LABEL_PT or 8.5, zorder=5)
    ours = d[(d.kind == "mistr") & (d.t == t) & (d.ct == t)]
    for (ps, cp, w), g in ours.fillna({"w": ""}).groupby(["ps", "cp", "w"]):
        g = g.sort_values("q")
        col = PAIR_COL.get((ps, f"c{w}p{cp}" if w else f"c{cp}"), S4S2_COL)
        # (paper: lone stars, as fig 03)
        ax.plot(g.x, g.test_primary, "*" if LABEL_PT else "-*", color=col, lw=2.4 * K,
                ms=STAR * K, mec=col, mew=0 if LABEL_PT else 1.2 * K,
                zorder=6, label=rf"MiSTR $S_{{{ps}}}T_{{{t}}}+S_{{{cp}}}T_{{{t}}}$")
        for _, r in g.iterrows() if not LABEL_PT else ():
            ax.annotate(f"q{r.q:g}", (r.x, r.test_primary), xytext=(-6 * K, 4 * K),
                        textcoords="offset points", ha="right", fontsize=(LABEL_PT or 8.5) - 1,
                        color=rp.MUTED,
                        zorder=7)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, color=rp.GRID, lw=0.8 * K)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if lower:
        ax.invert_yaxis()
    if LABEL_PT:            # (paper: titles, labels and legends set by paper())
        return
    ax.set_ylabel(f"test {metric}" + (" (flipped)" if lower else "") + " $\\rightarrow$")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.set_xlabel("GMACs per sample, test (log scale)")
    ax.legend(loc="lower right", frameon=False, fontsize=9, handlelength=2.2)


PAPER_TITLE = {   # (task, series) -> panel title, subtitle (fig 03's two lines)
    ("pastis", "sea"): ("PASTIS", "crop types, mIoU, seasons"),
    ("pastis", "mon"): ("PASTIS", "crop types, mIoU, months"),
    ("planteur", "sea"): ("PLANTEUR", "crop types, mIoU"),
    ("biomassters", "sea"): ("BioMassters", "biomass, RMSE (flipped)"),
    ("yieldsat_raw", "sea"): ("YieldSAT", "yield, RMSE (flipped)"),
}
PAPER_PAIRS = [(16, "c8"), (12, "c12p6"), (8, "c4"), (6, "c6p3"), (4, "c4p2")]


def paper():
    """The appendix figure in fig 03's style (exp.viz.datasets_tradeoff.draw_paper): a 2 x 2
    grid across the CVPR text width, Times text, STIX maths, TrueType fonts, lone stars, the fixed
    curves' two ends named, MiSTR's pairs (colour) and the fixed baselines in legends below."""
    global K, LABEL_PT, STAR
    K, LABEL_PT, STAR = 0.55, 7.5, 10
    with plt.rc_context({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "font.family": ["Liberation Serif", "DejaVu Sans"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        # (2 x 2 grid, the legends side by side below it)
        fig, grid = plt.subplots(2, 2, figsize=(6.875, 7.0), facecolor=rp.SURFACE)
        axes = grid.flat[:len(PANELS)]
        for i, (ax, spec) in enumerate(zip(axes, PANELS)):
            ax.set_facecolor(rp.SURFACE)
            panel(ax, *spec)
            ax.margins(0.1)
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo, hi * 2.4)       # (room for the end labels)
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelsize=8)
            ax.set_xlabel("GMACs per sample")
            if i % 2 == 0:
                ax.set_ylabel("test metric $\\rightarrow$")
            name, sub = PAPER_TITLE[(spec[0], spec[2])]
            ax.set_title(name, loc="left", fontweight="bold", pad=13)
            ax.text(0, 1.02, sub, fontsize=8, transform=ax.transAxes, va="bottom")
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.95, wspace=0.25,
                            hspace=0.35)
        star = dict(marker="*", ls="none", ms=11 * K, mew=0)
        h = [plt.Line2D([], [], color=PAIR_COL.get(k, S4S2_COL), **star) for k in PAPER_PAIRS]
        lab = [rf"$S_{{{ps}}}$ & $S_{{{int(g[1:].split('p')[-1])}}}$" if "p" in g
               else rf"$S_{{{ps}}}$ & $S_{{{g[1:]}}}$" for ps, g in PAPER_PAIRS]
        leg = fig.legend(h, lab, loc="upper left", borderaxespad=0, ncol=3, frameon=False,
                         title="\u2605 MiSTR TerraMind (ours)",
                         title_fontproperties={"weight": "bold"}, alignment="left",
                         handlelength=1.2, columnspacing=1.2)
        fig.add_artist(leg)
        h = [plt.Line2D([], [], color=rp.INK, marker=FAM["sea"][1], ms=7 * K, ls=FAM["sea"][0],
                        lw=1.2 * K, mfc=rp.SURFACE, alpha=0.75)]
        leg2 = fig.legend(h, ["seasonal inputs"], loc="upper left", borderaxespad=0,
                          frameon=False, title="fixed-res TerraMind",
                          title_fontproperties={"weight": "bold"}, alignment="left",
                          handlelength=2.6)
        r = fig.canvas.get_renderer()
        to_fig = fig.transFigure.inverted()
        span = to_fig.transform_bbox(Bbox.union([ax.get_tightbbox(r) for ax in axes]))
        w1, w2 = (to_fig.transform_bbox(lg.get_window_extent(r)).width for lg in (leg, leg2))
        left = (span.x0 + span.x1 - w1 - 0.06 - w2) / 2
        leg.set_bbox_to_anchor((left, span.y0 - 0.015), transform=fig.transFigure)
        leg2.set_bbox_to_anchor((left + w1 + 0.06, span.y0 - 0.015), transform=fig.transFigure)
        fig.savefig(PAPER_OUT, facecolor=rp.SURFACE, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    K, LABEL_PT, STAR = 1.0, None, 13
    print(PAPER_OUT)


def main():
    if sys.argv[1:] == ["paper"]:
        return paper()
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(5.2 * len(PANELS), 5.2),
                             facecolor=rp.SURFACE)
    for ax, spec in zip(axes, PANELS):
        ax.set_facecolor(rp.SURFACE)
        panel(ax, *spec)
    fig.suptitle("MiSTR on TerraMind-1.0-tiny, space-only selection, 1 seed",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=150, facecolor=rp.SURFACE)
    print(OUT)


if __name__ == "__main__":
    main()
