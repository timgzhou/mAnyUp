"""Simplified dedicated MiSTR (nht + npr: no crop embedding, no log-months prior; warm from the
plotted dedicated checkpoints, scripts/slurm/mixres_simpw.sh) against the paper figure's dedicated
points and the fixed-resolution models, accuracy vs GMACs. A separate figure from
exp.viz.datasets_tradeoff (whose panels, pairs, colours and fixed baselines it reuses):
    stars           dedicated MiSTR as plotted in the paper figure (seed mean where seeds exist)
    filled circles  the simplified model of each star (seed 0)
    gray            fixed resolution (seasonal dashed squares, monthly solid diamonds)

    python -m exp.viz.simp_tradeoff [--tasks pastis planteur biomassters yieldsat_raw]
-> figures/simp_tradeoff.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exp.viz import datasets_tradeoff as dt  # noqa: E402
from exp.viz import res_pairs_tradeoff as rp  # noqa: E402
from exp.viz import rst_tradeoff as rt  # noqa: E402
from exp.viz.spacetime_tradeoff import pair_name  # noqa: E402


def simplified(d, task, ps, geo, base):
    """(GMACs, metric) of the simplified warm model of a pair at q_s 1/8, 1/4, 1/2."""
    pts = []
    for q in dt.QS:
        pat = (rf"^mixres_{task}_ps{ps}_quadg-skip-qs{q:g}-qt0\.5-hhone-crop-score-xhr-nht-npr"
               rf"_n0_{geo}_warm_seed\d+_")
        m = dt.seed_mean(d[d.run.str.contains(pat)], base)
        if m:
            pts.append(m)
    return sorted(pts)


def panel(ax, task):
    title, ylabel, lower = rt.TITLE[task]
    d = dt.rows(task)
    fx = dt.fixed(task, d)
    lr = {ps: x for f, ps, x, _ in fx if f == "sea"}
    fx = dt.overlap(fx, d, task)
    for fam in ("sea", "mon"):
        pts = sorted((x, y) for f, _, x, y in fx if f == fam)
        ls, mk, filled, _ = dt.FAM[fam]
        ax.plot(*zip(*pts), ls + mk, color="0.55", lw=1.1, ms=5.5,
                mfc="0.55" if filled else rp.SURFACE, mec="0.55", mew=1.2, zorder=2)
    for ps, geo in dt.PAIRS:
        col, base = dt.PAIR_COL[(ps, geo)], lr.get(ps)
        p = rt.dedicated(d, task, ps, geo, base)
        if p:
            ax.plot(*zip(*p), "-*", color=col, lw=1.0, ms=11, mec=rp.SURFACE, mew=0.6,
                    alpha=0.9, zorder=4)
        p = simplified(d, task, ps, geo, base)
        if p:
            ax.plot(*zip(*p), ":o", color=col, lw=1.6, ms=6.5, mfc=rp.SURFACE, mec=col,
                    mew=1.6, zorder=5)
    ax.set_xscale("log")
    if lower:
        ax.invert_yaxis()
    ax.grid(True, color=rp.GRID, lw=0.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    name, kind = title.rstrip(")").split(" (")
    ax.set_title(f"{name}  ({kind})", loc="left", fontweight="bold", fontsize=11)
    ax.set_xlabel("GMACs per sample (log scale)")
    ax.set_ylabel(ylabel + (" (flipped direction)" if lower else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+",
                    default=["pastis", "planteur", "biomassters", "yieldsat_raw"])
    a = ap.parse_args()
    dt.XT = "-xhr"
    n = len(a.tasks)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.6), facecolor=rp.SURFACE, squeeze=False)
    for ax, t in zip(axes.flat, a.tasks):
        ax.set_facecolor(rp.SURFACE)
        panel(ax, t)
    pairs = [plt.Line2D([], [], color=dt.PAIR_COL[k], marker="s", ls="none", ms=8)
             for k in dt.PAIRS]
    fig.add_artist(fig.legend(pairs, [pair_name(*k) for k in dt.PAIRS], loc="upper left",
                              ncol=3, frameon=False, title="resolution pair (colour)",
                              alignment="left", bbox_to_anchor=(0.06, 0.2),
                              title_fontproperties={"weight": "bold"}))
    k = dict(color=rp.INK)
    kinds = [plt.Line2D([], [], marker="*", ms=11, ls="-", lw=1.0, **k),
             plt.Line2D([], [], marker="o", ms=6.5, ls=":", lw=1.6, mfc=rp.SURFACE, mew=1.6,
                        **k),
             plt.Line2D([], [], marker="s", ms=5.5, ls="--", lw=1.1, mfc=rp.SURFACE,
                        color="0.55", mew=1.2),
             plt.Line2D([], [], marker="D", ms=5.5, ls="-", lw=1.1, color="0.55")]
    fig.legend(kinds, ["dedicated, as in the paper figure",
                       "simplified: no crop embedding, no months prior (seed 0)",
                       "fixed resolution, seasonal inputs", "fixed resolution, monthly inputs"],
               loc="upper left", ncol=2, frameon=False, title="model (marker)", alignment="left",
               bbox_to_anchor=(0.5, 0.2), title_fontproperties={"weight": "bold"})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.3, wspace=0.25)
    out = Path("figures/simp_tradeoff.png")
    fig.savefig(out, dpi=200, facecolor=rp.SURFACE, bbox_inches="tight", pad_inches=0.1)
    print(out)


if __name__ == "__main__":
    main()
