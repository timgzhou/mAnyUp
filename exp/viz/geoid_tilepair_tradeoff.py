"""GEOID-Flood 512 px same-scene tile pairs: change-detection IoU vs measured GMACs, spatial-only MiSTR.

Rows: results/geoidchange/tilepair.jsonl (exp.geoidchange.tilepair; mean over seeds, test split).
Cost: results/geoidchange/tilepair_flops.csv (exp.geoidchange.tilepair_flops, MACs per sample of the
whole forward pass, both dates). Fixed-resolution OlmoEarth tiny (ps16 .. ps128) = black line;
MiSTR = coarse pass at psL + crops at psC in the entropy / random windows (q = 1/16, 1/8, 1/4 of the
crop windows), one curve per (L, C), colour = crop size.

    python -m exp.viz.geoid_tilepair_tradeoff     -> figures/geoidchange/tilepair_gmac.{png,pdf}
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path("figures/geoidchange")
CROP_COLOR = {16: "#2a78d6", 32: "#eb6834", 64: "#1baf7a"}     # categorical slots 1-3
# within a crop size: one hue, darker = finer coarse pass (a magnitude, so a single-hue ramp)
MIX = {(32, 16): -0.35, (64, 16): 0.0, (64, 32): -0.45, (80, 32): -0.22, (96, 32): 0.0, (112, 32): 0.3,
       (128, 32): 0.55, (128, 64): 0.0}
CURVES = [(32, 16), (64, 16), (64, 32), (80, 32), (96, 32), (112, 32), (128, 32), (128, 64)]


def shade(L, C):
    import matplotlib.colors as mc
    c = mc.to_rgb(CROP_COLOR[C])
    m = MIX.get((L, C), 0.0)
    tgt = (1, 1, 1) if m > 0 else (0, 0, 0)
    return tuple(a + abs(m) * (b - a) for a, b in zip(c, tgt))
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})


def load():
    cost = {}
    for r in csv.DictReader(open("results/geoidchange/tilepair_flops.csv")):
        cost[(int(r["lr_ps"]), int(r["crop"]), float(r["q"]))] = float(r["gmac"])
    acc = defaultdict(list)
    for line in open("results/geoidchange/tilepair.jsonl"):
        r = json.loads(line)
        if "smoke" in r["name"] or r["name"].endswith("_cont"):
            continue
        cp = r["crop"] if r["q"] > 0 else 0
        sel = "fixed" if r["q"] == 0 else r["sel"]
        acc[(r["target"], sel, r["lr_ps"], cp, r["q"])].append(r["test"])
    pts = defaultdict(list)          # (target, sel, L, C) -> [(gmac, iou, q, n)]
    for (tg, sel, L, C, q), v in acc.items():
        pts[(tg, sel, L, C)].append((cost[(L, C, q)], sum(v) / len(v), q, len(v)))
    return {k: sorted(v) for k, v in pts.items()}


def panel(ax, pts, target, title):
    fx = sorted((p for (tg, sel, L, C), v in pts.items() if tg == target and sel == "fixed"
                 for p in [(v[0][0], v[0][1], L)]))
    ax.plot([p[0] for p in fx], [p[1] for p in fx], color=INK, lw=1.4, marker="o", ms=4.5, zorder=3)
    for g, y, L in fx:
        ax.annotate(f"ps{L}", (g, y), xytext=(4, -9), textcoords="offset points", fontsize=7.5, color=INK)
    for (tg, sel, L, C), v in sorted(pts.items()):
        if tg != target or sel == "fixed":
            continue
        col = shade(L, C)
        ent = sel == "entropy"
        ax.plot([p[0] for p in v], [p[1] for p in v], color=col, lw=1.2 if ent else 0.9,
                ls="-" if ent else (0, (3, 2)), alpha=1 if ent else 0.55, zorder=4 if ent else 2)
        ax.scatter([p[0] for p in v], [p[1] for p in v], marker="*" if ent else "o",
                   s=55 if ent else 16, facecolor=col if ent else "white", edgecolor=col,
                   linewidth=0.6 if ent else 0.9, zorder=5 if ent else 2, alpha=1 if ent else 0.7)
    ax.set_xscale("log")
    ax.set_xlabel("encoder GMACs per sample (pre + post, log scale)")
    ax.set_title(title, fontsize=9.5, loc="left")
    ax.grid(True, which="major", color="#e6e5e1", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    pts = load()
    fig, axes = plt.subplots(1, 2, figsize=(6.875, 3.4))
    panel(axes[0], pts, "flood", r"$\bf{Flood}$ (CEMS flood mask), test IoU")
    panel(axes[1], pts, "water", r"$\bf{Water}$ (permanent water $\cup$ flood), test IoU")
    axes[0].set_ylabel(r"test IoU $\rightarrow$")
    handles = [Line2D([], [], color=shade(L, C), marker="*", ms=8, lw=1.2, label=f"MiSTR ps{L} + {C} px crops")
               for L, C in CURVES]
    handles += [Line2D([], [], color=INK, marker="o", ms=4.5, lw=1.4, label="fixed resolution"),
                Line2D([], [], color=MUTED, marker="o", mfc="white", ms=4, lw=0.9, ls=(0, (3, 2)),
                       label="MiSTR, random windows")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"tilepair_gmac.{ext}", dpi=220, bbox_inches="tight")
    print(OUT / "tilepair_gmac.png")


if __name__ == "__main__":
    main()
