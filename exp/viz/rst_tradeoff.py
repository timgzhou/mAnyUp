"""One MiSTR model for all budgets (rst, scripts/slurm/mixres_rst.sh) against the dedicated
per-budget models and the fixed-resolution models, accuracy vs GMACs. A separate figure from
exp.viz.datasets_tradeoff (whose panels, pairs, colours and fixed baselines it reuses):
    stars           dedicated MiSTR, one model per q_s (the paper figure's points; seed mean)
    filled circles  rst, ONE model per pair, tested at q_s 1/8, 1/4, 1/2, one season per window
    open circles    the same rst model, + 0.2 extra seasons (time_extra 0.2)
    gray            fixed resolution (seasonal dashed squares, monthly solid diamonds)
rst is seed 0, from scratch, nht + npr (no crop embedding, no log-months prior).

    python -m exp.viz.rst_tradeoff [--tasks planteur pastis]
-> figures/rst_tradeoff.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exp.viz import datasets_tradeoff as dt  # noqa: E402
from exp.viz import res_pairs_tradeoff as rp  # noqa: E402
from exp.viz.spacetime_tradeoff import pair_name  # noqa: E402

RST = "-rs0.125_0.25_0.5-rt0_0.2_0.4-xhr-nht-npr-s1o"
TITLE = {t: (title, y, lower) for t, title, y, lower in dt.SEG}


def dedicated(d, task, ps, geo, base):
    """The paper figure's MiSTR points of a pair (dedicated model per q_s)."""
    if (ps, geo) in ((16, "c8"), (8, "c4")):
        return dt.ours(d, task, ps, "one", base)
    return dt.sched_pair(d, task, ps, geo, base)


def rst(task, ps, geo, base, tx):
    """(GMACs, metric) of the rst model of a pair at q_s 1/8, 1/4, 1/2 and time_extra tx."""
    d = dt.pd.read_csv(f"results/{task}/mixres.csv", low_memory=False)
    if "eval_budget" not in d:
        return []
    d = d[d.run.str.contains(rf"^mixres_{task}_ps{ps}_quadg-skip-qs0\.5-qt0\.5-hhone-crop-score"
                             + RST.replace(".", r"\.") + rf"\d+_n0_{geo}_seed\d+_")
          & d.eval_budget.notna() & (d["select.quadrant.time_extra"] == tx)]
    d = d.drop_duplicates("eval_budget", keep="last")
    return sorted((dt.test_cost(r, base), r.test_primary) for _, r in d.iterrows())


def panel(ax, task):
    title, ylabel, lower = TITLE[task]
    d = dt.rows(task)
    fx = dt.fixed(task, d)
    lr = {ps: x for f, ps, x, _ in fx if f == "sea"}
    fx = dt.overlap(fx, d, task)     # (the paper figure's cut: within 2x of MiSTR's costliest)
    for fam in ("sea", "mon"):
        pts = sorted((x, y) for f, _, x, y in fx if f == fam)
        ls, mk, filled, _ = dt.FAM[fam]
        ax.plot(*zip(*pts), ls + mk, color="0.55", lw=1.1, ms=5.5,
                mfc="0.55" if filled else rp.SURFACE, mec="0.55", mew=1.2, zorder=2)
        for f, ps, x, y in fx:
            if f == fam and ps in (16, min(p for g, p, *_ in fx if g == fam)):
                ax.annotate(rf"$S_{{{ps}}}T_{{{fam}}}$", (x, y), xytext=(4, -4),
                            textcoords="offset points", ha="left", va="top", fontsize=8,
                            color="0.35")
    for ps, geo in dt.PAIRS:
        col, base = dt.PAIR_COL[(ps, geo)], lr.get(ps)
        p = dedicated(d, task, ps, geo, base)
        if p:
            ax.plot(*zip(*p), "-*", color=col, lw=1.0, ms=11, mec=rp.SURFACE, mew=0.6,
                    alpha=0.9, zorder=4)
        p = rst(task, ps, geo, base, 0.0)
        if p:
            ax.plot(*zip(*p), "-o", color=col, lw=2.0, ms=6.5, mec=rp.SURFACE, mew=1.0,
                    zorder=5)
        p = rst(task, ps, geo, base, 0.2)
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
    ap.add_argument("--tasks", nargs="+", default=["planteur", "pastis"])
    a = ap.parse_args()
    dt.XT = "-xhr"
    fig, axes = plt.subplots(1, len(a.tasks), figsize=(6.2 * len(a.tasks), 6.4),
                             facecolor=rp.SURFACE, squeeze=False)
    for ax, t in zip(axes.flat, a.tasks):
        ax.set_facecolor(rp.SURFACE)
        panel(ax, t)
    pairs = [plt.Line2D([], [], color=dt.PAIR_COL[k], marker="s", ls="none", ms=8)
             for k in dt.PAIRS]
    leg = fig.legend(pairs, [pair_name(*k) for k in dt.PAIRS], loc="upper left", ncol=2,
                     frameon=False, title="resolution pair (colour)", alignment="left",
                     bbox_to_anchor=(0.06, 0.205), title_fontproperties={"weight": "bold"})
    fig.add_artist(leg)
    k = dict(color=rp.INK)
    kinds = [plt.Line2D([], [], marker="*", ms=11, ls="-", lw=1.0, **k),
             plt.Line2D([], [], marker="o", ms=6.5, ls="-", lw=2.0, **k),
             plt.Line2D([], [], marker="o", ms=6.5, ls=":", lw=1.6, mfc=rp.SURFACE, mew=1.6,
                        **k),
             plt.Line2D([], [], marker="s", ms=5.5, ls="--", lw=1.1, mfc=rp.SURFACE,
                        color="0.55", mew=1.2),
             plt.Line2D([], [], marker="D", ms=5.5, ls="-", lw=1.1, color="0.55")]
    fig.legend(kinds, ["dedicated: one model per $q_s$ (1/8, 1/4, 1/2)",
                       "rst: one model for all $q_s$, 1 season / window",
                       "rst, same model + 0.2 extra seasons",
                       "fixed resolution, seasonal inputs", "fixed resolution, monthly inputs"],
               loc="upper left", frameon=False, title="model (marker)", alignment="left",
               bbox_to_anchor=(0.45, 0.205), title_fontproperties={"weight": "bold"})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.3, wspace=0.22)
    out = Path("figures/rst_tradeoff.png")
    fig.savefig(out, dpi=200, facecolor=rp.SURFACE, bbox_inches="tight", pad_inches=0.1)
    print(out)


if __name__ == "__main__":
    main()
