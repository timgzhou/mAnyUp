"""Appendix figure: accuracy vs MEASURED latency per sample at larger tiles (Fig 21's style):

    [legend] [64 px] [128 px] [256 px]     row 1: OlmoEarth Tiny (+ APT, vid-TLDR)
             [64 px] [128 px] [256 px]     row 2: OlmoEarth Base

PASTIS. Latency from exp.bench.mistr_throughput --tiles (results/pastis/throughput_tile.csv:
L40S, trained weights, k x k test samples mosaicked into one 64k-px tile, the selection
threshold refit on mosaicked val so each run keeps its budget), each run at its FASTEST batch as
Fig 21: 32-256 at 64 px, 8-64 at 128 px, 2-16 at 256 px (halved on OOM). Fixed models slower
than twice the slowest MiSTR point of a panel are left out (Fig 21's rule). The y value is the configuration's test metric
(64-px evaluation, mean over its seeds), the same in every column: only the cost moves.
MiSTR at 128 / 256 px: resolution pairs whose patch sizes divide 64 only (S16+S8, S8+S4, S4+S2;
the padded split-window pairs assume 64-px tiles). Baselines: Fig 21's set (best-val lr,
exp.viz.baselines_r1.baselines); runs out of memory at batch 1 are listed, not drawn.
Base: every `_base_` fixed / MiSTR run with one season per window (the 2026-11-18/19
high-resolution runs included: batch 16, 10-epoch warm-up).

    python -m exp.viz.tile_throughput  -> figures/paper/25_MiSTR-throughput-tiles.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402
import pandas as pd  # noqa: E402

from exp.viz import baselines_params as bp  # noqa: E402
from exp.viz import baselines_r1 as b1  # noqa: E402
from exp.viz import res_pairs_tradeoff as rp  # noqa: E402
from exp.viz import round1_main as r1  # noqa: E402

TASK = "pastis"
TILES = (64, 128, 256)
BASELINES = ("apt", "tldr")
FIXED = {"season": ("s", rp.SURFACE), "month": ("D", rp.INK)}     # marker, face
STAR, DOT = 60, 20                                                  # pt^2
OUT = "figures/paper/25_MiSTR-throughput-tiles.pdf"


def cfg(run: pd.Series) -> pd.Series:
    return run.str.replace(r"_seed\d+_[0-9a-f]+$", "", regex=True)


def results(backbone: str) -> pd.DataFrame:
    """Per run: kind, family, metric (0-100), from results/pastis/mistr.csv."""
    if backbone == "tiny":
        d = r1.rows(TASK)
        b = b1.baselines(d, False)
        keep = pd.concat([b[k] for k in BASELINES]).run
        d = d[d.run.str.match("(fixed|mistr)_") | d.run.isin(keep)]
    else:
        d = pd.read_csv(f"results/{TASK}/mistr.csv", low_memory=False)
        if "eval_percentage" in d:
            d = d[d.eval_percentage.isna()]
        d = d[d["model.backbone"].fillna("tiny") == "base"].drop_duplicates("run", keep="last")
        d = d[d.run.str.match(r"(fixed|mistr)_") & ~d.run.str.contains("_x1_|_xdis")]
        d = r1.pct(d, TASK)
    return d.assign(kind=d.run.str.extract(r"^([a-z]+)_")[0], cfg=cfg(d.run))


def points(backbone: str, tile: int) -> pd.DataFrame:
    """One row per configuration measured at this tile: ms per sample, metric (seed mean)."""
    d = results(backbone)
    t = pd.read_csv(f"results/{TASK}/throughput_tile.csv")
    t = t[t.tile == tile]
    oom = t[t.get("oom", pd.Series(False, index=t.index)).fillna(False).astype(bool)]
    t = t[~t.index.isin(oom.index)].groupby("run").samples_s.max()     # each run at its best batch
    oom = oom[~oom.run.isin(t.index)]          # lost: out of memory at every batch tried
    ms = (1000 / t).groupby(cfg(t.index.to_series())).mean()
    g = d.groupby("cfg").agg(metric=("test_primary", "mean"), kind=("kind", "first"),
                             time=("model.coarse_time", "first"))
    g = g.assign(ms=g.index.map(ms)).dropna(subset=["ms"])
    # as Fig 21: fixed models slower than twice the slowest MiSTR point are left out
    top = 2 * g[g.kind == "mistr"].ms.max()
    g = g[(g.kind != "fixed") | (g.ms <= top)]
    lost = sorted(set(cfg(oom.run)) & set(d.cfg))
    return g, lost


def panel(ax, backbone, tile, first_row, first_col):
    g, lost = points(backbone, tile)
    print(f"== {backbone} {tile} px: {len(g)} configurations")
    for fam, (mk, face) in FIXED.items():
        p = g[(g.kind == "fixed") & (g.time == fam)]
        ax.scatter(p.ms, p.metric, s=16, marker=mk, facecolors=face, edgecolors=rp.INK,
                   linewidths=.8, alpha=.75, zorder=2)
    for key in BASELINES:
        p = g[g.kind == key]
        ax.scatter(p.ms, p.metric, s=DOT, color=bp.COLOR[key], alpha=.45,
                   edgecolors=bp.COLOR[key], linewidths=.8, zorder=3)
    p = g[g.kind == "mistr"]
    ax.scatter(p.ms, p.metric, s=STAR, marker="*", color=bp.OURS, edgecolors=rp.SURFACE,
               linewidths=.4, zorder=5)
    for k, r in g.sort_values("ms").iterrows():
        print(f"  {k[:70]:70s} {r.ms:9.2f} ms  {r.metric:.2f}")
    if lost:
        print(f"  out of memory at batch 1: {lost}")

    ax.set_xscale("log")
    ax.margins(.08)
    lo, hi = ax.get_xlim()      # (wide ranges: decades only, so the labels do not collide)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if hi / lo < 150 else (1, 3)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_box_aspect(1)
    ax.set_facecolor(rp.SURFACE)
    ax.grid(alpha=.2, lw=.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if not first_row:
        ax.set_xlabel("latency/sample (ms, 1/throughput)")
    if first_row:
        ax.set_title(f"{tile}$\\times${tile} px tiles", loc="left", fontweight="bold", pad=6)
    if first_col:
        ax.set_ylabel(("OlmoEarth Tiny" if backbone == "tiny" else r"OlmoEarth $\bf{Base}$")
                      + "\ntest mIoU $\\rightarrow$")


def legend(ax):
    ax.axis("off")
    star = plt.Line2D([], [], ls="none", marker="*", ms=9, color=bp.OURS, mec=rp.SURFACE,
                      mew=.4)
    dots = [plt.Line2D([], [], ls="none", marker="o", ms=4.6, color=bp.COLOR[k], alpha=.45,
                       mec=bp.COLOR[k], mew=.8) for k in BASELINES]
    fixed = [plt.Line2D([], [], ls="none", marker=mk, ms=4, mfc=face, mec=rp.INK, mew=.8,
                        alpha=.75) for mk, face in FIXED.values()]
    labels = ([b1.NAMES["mistr"]] + [b1.NAMES[k] for k in BASELINES]
              + [b1.NAMES["sea"], b1.NAMES["mon"]])
    ax.legend([star, *dots, *fixed], labels, loc="center left", frameon=False, handlelength=1,
              handletextpad=.5, labelspacing=.55, borderaxespad=0)


def main():
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "font.family": ["Liberation Serif", "DejaVu Sans"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(6.875, 4.2), facecolor=rp.SURFACE)
        gs = fig.add_gridspec(2, 4, width_ratios=[.58, 1, 1, 1], wspace=.38, hspace=.3,
                              left=.0, right=.995, bottom=.1, top=.94)
        for i, backbone in enumerate(("tiny", "base")):
            for j, tile in enumerate(TILES):
                panel(fig.add_subplot(gs[i, j + 1]), backbone, tile, i == 0, j == 0)
        legend(fig.add_subplot(gs[:, 0]))
        Path(OUT).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, facecolor=rp.SURFACE, bbox_inches="tight", pad_inches=.02)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
