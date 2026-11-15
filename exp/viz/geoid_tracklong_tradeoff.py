"""GEOID-Flood flood tracking on LONG series (round L, trkL_*): 3-class mIoU and mean boundary IoU on the labelled
date vs measured GMACs, one column per series length T (8 / 16 / 32 passes).

Rows: results/geoidchange/tiletrack.jsonl (test_set=long; exp.geoidchange.tiletrack data=long), mean over the
seeds present. Cost: results/geoidchange/tiletrack_long_flops.csv (exp.geoidchange.tiletrack_flops long; MACs per
sample of the whole T-pass forward). Fixed resolution (black line) = the 20-epoch fixed models (trkL_..._fixPS;
the +8-epoch crop-free cont runs score lower or equal, so the line is the stronger baseline); MiSTR = coarse pass
at psL + psC crops by the joint selector, ABSOLUTE budget q x 4 passes x W^2 crops (q = 6.25 / 12.5 / 25 %, the
same crop count at every T). The dashed grey line in the T = 16 / 32 panels is fixed S32 at T = 8 (for reference).

    python -m exp.viz.geoid_tracklong_tradeoff [ref_n=1]   -> figures/geoidchange/tracking_long_gmac_r{ref_n}.pdf
"""
import csv
import json
import re
import sys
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
TS = (8, 16, 32)
CURVES = [(128, 32), (64, 32)]
COLOR = {(128, 64): "#1baf7a", (128, 32): "#eb6834", (64, 32): "#2a78d6"}   # as geoid_tiletrack_tradeoff
METRICS = [("miou", "mIoU"), ("biou", "bIoU")]


def load(ref_n):
    cost = {(int(r["T"]), int(r["lr_ps"]), int(r["crop"]), float(r["q"])): float(r["gmac"])
            for r in csv.DictReader(open(f"{RES}/tiletrack_long_flops.csv")) if int(r["ref_n"]) == ref_n}
    acc = defaultdict(dict)                         # (T, kind, L, C, q) -> {seed: test dict}
    for line in open(f"{RES}/tiletrack.jsonl"):
        r = json.loads(line)
        m = re.fullmatch(r"trkL_T(\d+)_r(\d)_(fix(\d+)(_cont)?|(\d+)c(\d+))", r["name"])
        if not m or int(m[2]) != ref_n:
            continue
        T = int(m[1])
        if m[4]:
            if m[5]:
                continue                            # cont: not plotted (<= fixed)
            acc[(T, "fixed", int(m[4]), 0, 0.0)][r["seed"]] = r["test"]["none"]
        else:
            acc[(T, "mixed", int(m[6]), int(m[7]), r["q"])][r["seed"]] = r["test"]["joint"]
    pts = defaultdict(list)                         # (T, kind, L, C) -> [(gmac, {metric}, n_seeds, label)]
    for (T, kind, L, C, q), v in acc.items():
        g = cost[(T, L, C, q)]
        pts[(T, kind, L, C)].append((g, {k: sum(x[k] for x in v.values()) / len(v) for k, _ in METRICS},
                                     len(v), L))
    return {k: sorted(v, key=lambda p: p[0]) for k, v in pts.items()}


def style(ax):
    ax.set_xscale("log")
    ax.grid(True, which="major", color="#e6e5e1", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    ref_n = int(kw.get("ref_n", 1))
    pts = load(ref_n)
    fig, axes = plt.subplots(2, 3, figsize=(6.875, 3.9), sharex=True, sharey="row")
    for c, T in enumerate(TS):
        for r, (met, lab) in enumerate(METRICS):
            ax = axes[r, c]
            style(ax)
            fx = pts.get((T, "fixed", 0, 0), [])
            fx = sorted((p for (t, k, L, C), v in pts.items() if t == T and k == "fixed" for p in v),
                        key=lambda p: p[0])
            ax.plot([p[0] for p in fx], [p[1][met] for p in fx], color=INK, lw=1.3, marker="o", ms=4, zorder=3)
            for g, y, n, L in fx:
                ax.annotate(f"$S_{{{L}}}$", (g, y[met]), xytext=(4, -9), textcoords="offset points", fontsize=7,
                            color=INK)
            if T != 8:
                ref = [p for p in pts.get((8, "fixed", 32, 0), [])]
                if ref:
                    ax.axhline(ref[0][1][met], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
            for L, C in CURVES:
                v = pts.get((T, "mixed", L, C), [])
                if v:
                    ax.plot([p[0] for p in v], [p[1][met] for p in v], color=COLOR[(L, C)], lw=0.8, zorder=4)
                    ax.scatter([p[0] for p in v], [p[1][met] for p in v], marker="*", s=55, color=COLOR[(L, C)],
                               edgecolor="none", zorder=5)
                    for p in v:
                        if p[2] < 2:                                   # one seed only: hollow ring
                            ax.scatter([p[0]], [p[1][met]], marker="o", s=60, facecolor="none",
                                       edgecolor=COLOR[(L, C)], lw=0.6, zorder=5)
            if r == 0:
                ax.set_title(f"T = {T} passes", fontsize=8.5, pad=3)
            if c == 0:
                ax.set_ylabel(f"{lab} " + r"$\uparrow$", fontsize=8)
            if r == 1:
                ax.set_xlabel("GMACs per sample (log)", fontsize=7.5)
    h = [Line2D([], [], color=COLOR[(L, C)], marker="*", ls="-", lw=0.8, ms=8, mew=0) for L, C in CURVES]
    h += [Line2D([], [], color=INK, marker="o", ms=4, lw=1.3), Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 2))),
          Line2D([], [], marker="o", ls="none", ms=6, mfc="none", mec=MUTED, mew=0.6)]
    labs = [f"MiSTR $S_{{{L}}}$ & $S_{{{C}}}$ (q 6.25 / 12.5 / 25 % of 4 passes)" for L, C in CURVES] + \
        ["fixed resolution", "fixed $S_{32}$ at T = 8", "1 seed (others: mean of 2)"]
    fig.legend(h, labs, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.06),
               handlelength=1.6, columnspacing=1.0)
    ref_txt = "no reference (head on $f_t$)" if ref_n == 0 else "reference = first pass"
    fig.suptitle(f"GEOID-Flood tracking, long dense series, {ref_txt}: labelled-date scores vs compute",
                 fontsize=8.5, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=0.6, w_pad=0.6)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"tracking_long_gmac_r{ref_n}.pdf"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main(sys.argv[1:])
