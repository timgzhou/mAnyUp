"""GEOID-Flood flood tracking: 3-class mIoU and mean boundary IoU on the labelled date vs measured GMACs.

Rows: results/geoidchange/tiletrack.jsonl, monthly-trained models (trkM_*; exp.geoidchange.tiletrack
data=monthly), scored on the DENSE test series (split "test"), mean over the seeds present.
Cost: results/geoidchange/tiletrack_flops.csv (exp.geoidchange.tiletrack_flops; MACs per sample of the whole
8-timestep forward pass). Fixed-resolution OlmoEarth tiny (ps128 / ps64 / ps32) = black line, using the models
trained 8 more epochs with no crops (trkM_fixPS_cont: the same total training as the mixed-res models, which are
8 crop epochs on top of the 20-epoch fixed model); mixed resolution =
coarse pass at psL + psC crops chosen by the joint selector at q = 6.25 / 12.5 / 25 % of all sequence crop
slots (stars; at most MAX_Q = 25 %).

    python -m exp.viz.geoid_tiletrack_tradeoff     -> figures/geoidchange/tracking_gmac.pdf
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from exp.viz.geoid_tilepair_tradeoff import INK, MUTED  # noqa: E402  (same ink / rcParams)

plt.rcParams["font.family"] = ["Liberation Serif", "DejaVu Sans"]       # DejaVu for the legend's star

OUT = Path("figures/geoidchange")
RES = "results/geoidchange"
CURVES = [(128, 64), (128, 32), (64, 32)]
COLOR = {(128, 64): "#1baf7a", (128, 32): "#eb6834", (64, 32): "#2a78d6"}   # categorical order
MAX_Q = 0.25                 # budgets above 25 % of the sequence crop slots are not shown
METRICS = [("miou", "mIoU"), ("biou", "bIoU")]                 # 3-class mIoU, mean boundary IoU


def load():
    cost = {(int(r["lr_ps"]), int(r["crop"]), float(r["q"]), r["sel"]): float(r["gmac"])
            for r in csv.DictReader(open(f"{RES}/tiletrack_flops.csv"))}
    acc = defaultdict(list)                    # (kind, L, C, q, sel) -> [test result dict] (one per seed)
    for line in open(f"{RES}/tiletrack.jsonl"):
        r = json.loads(line)
        n = r["name"]
        if m := re.fullmatch(r"trkM_fix(\d+)(_cont)?", n):
            acc[("cont" if m[2] else "fixed", r["lr_ps"], 0, 0.0, "none")].append(r["test"]["none"])
        elif re.fullmatch(r"trkM_\d+c\d+_q0\.25_tjoint", n):
            if r["q"] > MAX_Q:
                continue
            for sel in ("joint",):
                acc[("mixed", r["lr_ps"], r["crop"], r["q"], sel)].append(r["test"][sel])
    pts = defaultdict(list)                    # (kind, L, C, sel) -> [(gmac, {metric: mean}, n_seeds)]
    for (kind, L, C, q, sel), v in acc.items():
        g = cost[(L, C, q, sel)]
        pts[(kind, L, C, sel)].append((g, {k: sum(x[k] for x in v) / len(v) for k, _ in METRICS}, len(v)))
    return {k: sorted(v, key=lambda p: p[0]) for k, v in pts.items()}


def panel(ax, pts, metric, ylabel, bottom=True):
    fx = sorted((v[0][0], v[0][1][metric], L) for (kind, L, C, sel), v in pts.items() if kind == "cont")
    ax.plot([p[0] for p in fx], [p[1] for p in fx], color=INK, lw=1.4, marker="o", ms=4.5, zorder=3)
    for g, y, L in fx:
        ax.annotate(f"$S_{{{L}}}$", (g, y), xytext=(6, -3) if L == 128 else (4, -10), textcoords="offset points",
                    fontsize=7.5, color=INK, ha="left", va="top" if L == 128 else "baseline")
    for L, C in CURVES:
        for sel in ("joint",):
            v = pts.get(("mixed", L, C, sel))
            if not v:
                continue
            col, j = COLOR[(L, C)], sel == "joint"
            xs, ys = [p[0] for p in v], [p[1][metric] for p in v]
            ax.scatter(xs, ys, marker="*" if j else "o", s=60 if j else 16, facecolor=col if j else "white",
                       edgecolor=col, linewidth=0.6 if j else 0.9, zorder=5 if j else 2, alpha=1 if j else 0.7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.08 * (hi - lo), hi)                          # room for the ps128 label
    ax.set_xscale("log")
    if bottom:
        ax.set_xlabel("GMACs per sample (log scale)")
    ax.set_title(f"{ylabel} " + r"$\uparrow$", fontsize=8.5, loc="left", pad=3)
    ax.grid(True, which="major", color="#e6e5e1", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    pts = load()
    seeds = sorted({n for v in pts.values() for p in v for n in [p[2]]})
    fig, axes = plt.subplots(1, 2, figsize=(3.31, 2.4), sharex=True)        # one column of a 2-column paper
    for ax, (m, lab) in zip(axes, METRICS):
        panel(ax, pts, m, lab, bottom=False)
        ax.tick_params(axis="both", labelsize=7)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.25, 1, 1))
    r = fig.canvas.get_renderer()
    y_ticks = min(fig.transFigure.inverted().transform_bbox(ax.get_tightbbox(r)).y0 for ax in axes)
    xl = fig.text(0.5, y_ticks - 0.01, "GMACs per sample (log scale)", fontsize=8, ha="center",
                  va="top")
    y_leg = fig.transFigure.inverted().transform_bbox(xl.get_window_extent(r)).y0 - 0.03
    # one legend for both panels, below them (as exp.viz.datasets_tradeoff: stars grouped under
    # "MiSTR (ours)", one colour per resolution pair; the fixed-resolution line beside it), centred
    h = [Line2D([], [], color=COLOR[(L, C)], marker="*", ls="none", ms=8, mew=0) for L, C in CURVES]
    leg = fig.legend(h, [f"$S_{{{L}}}$ & $S_{{{C}}}$" for L, C in CURVES], loc="upper left", ncol=3,
                     bbox_to_anchor=(0, 0), frameon=False, fontsize=7.5, handlelength=0.9, handletextpad=0.3,
                     columnspacing=0.8, title="\u2605 MiSTR (ours)",
                     title_fontproperties={"weight": "bold", "size": 7.5}, alignment="left", borderaxespad=0)
    fig.add_artist(leg)
    leg2 = fig.legend([Line2D([], [], color=INK, marker="o", ms=4, lw=1.3)], ["fixed res"], loc="upper left",
                      bbox_to_anchor=(0, 0), frameon=False, fontsize=7.5, handlelength=1.5, handletextpad=0.3,
                      borderaxespad=0)
    w1, w2 = (lg.get_window_extent(r).width / fig.bbox.width for lg in (leg, leg2))
    gap = 0.04
    x0 = max(0.0, (1 - w1 - gap - w2) / 2)
    leg.set_bbox_to_anchor((x0, y_leg), transform=fig.transFigure)
    leg2.set_loc("lower left")                                     # on the colour row, under the title
    y_row = fig.transFigure.inverted().transform_bbox(leg.get_window_extent(r)).y0
    leg2.set_bbox_to_anchor((x0 + w1 + gap, y_row), transform=fig.transFigure)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf",):
        fig.savefig(OUT / f"tracking_gmac.{ext}", dpi=220, bbox_inches="tight")
    print(OUT / "tracking_gmac.pdf", "seeds per point:", seeds)


if __name__ == "__main__":
    main()
