"""One vs two seasons per picked window, PASTIS S8+S4 (understanding figure, not the paper).

Every coloured point is trained with the same protocol: warm from the round-1 S8+S4 q.25 (or
S8Tmon / S6+S3) checkpoint + 50 epochs at lr 3e-3 (logs/launch_cont_ctrl.sh,
launch_twostep_ctrl.sh, launch_joint_ctrl.sh), as vid-TLDR's fine-tuned arm. Grey dashed:
the round-1 fixed curves (100 epochs at 1e-3: a weaker protocol, context only).
Test mIoU at GMACs measured on the whole test split.

    python -m exp.viz.twostep_tradeoff  -> figures/twostep_tradeoff.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

R = Path("results/pastis")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # palette slots 1-4

ONE = ["3759c9ee", "99599e2d", "cab3abae"]          # 1 season: q .125 / .25 / .5
S63 = ["0a1cf95a", "fc77fb4f"]                      # S6+S3 q .25 / .5, 1 season
ANCHOR, ATT2 = "bbc69872", "a4543e65"               # 2 seasons, q .125
JOINT = {"jattn": "682fd84a", "jent": "8cfd2241", "jpair": "a0aff5e0"}
FIX_CONT, TLDR = "40786a58", "57ff15b8"             # fixed S8Tmon + 50; vid-TLDR best
FIX_R1 = {"Tsea": ["1c2a9a55", "859d6087", "3adff4d3", "04bff477"],
          "Tmon": ["c5ae376b", "124d6c5b", "df8d0c18", "13489da0"]}   # S16 / 12 / 8 / 6


def load():
    m = pd.read_csv(R / "mistr.csv", low_memory=False)
    if "eval_percentage" in m:
        m = m[m.eval_percentage.isna()]
    m = m.drop_duplicates("run", keep="last").set_index("run")
    tc = pd.read_csv(R / "test_cost.csv").drop_duplicates("run", keep="last").set_index("run")

    def pt(h):
        run = next(r for r in m.index if r.endswith("_" + h))
        g = m.at[run, "gmacs_test"] if "gmacs_test" in m and pd.notna(m.at[run, "gmacs_test"]) \
            else tc.at[run, "gmacs_test"]
        return float(g), float(m.at[run, "test_primary"])
    return pt


def main():
    pt = load()
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURF,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    one = [pt(h) for h in ONE]
    s63 = [pt(h) for h in S63]
    an, a2 = pt(ANCHOR), pt(ATT2)
    fc, td = pt(FIX_CONT), pt(TLDR)
    for k, ax in enumerate(axes):
        ax.set_facecolor(SURF)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if k == 0:              # context: round-1 fixed curves
            for fam, ls in (("Tsea", (0, (4, 3))), ("Tmon", (0, (1, 2)))):
                xs, ys = zip(*[pt(h) for h in FIX_R1[fam]])
                ax.plot(xs, ys, color="#a3a29d", lw=1.5, ls=ls, marker="o", ms=4, zorder=1,
                        label=f"fixed {fam[1:]}, round 1 (100 ep, lr 1e-3)")
        # same protocol (+50 ep @3e-3)
        x, y = zip(*one)
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8, mec=SURF, mew=2, zorder=3,
                label="MiSTR S8+S4, 1 season / window (q 1/8, 1/4, 1/2)")
        if k == 0:
            x, y = zip(*s63)
            ax.plot(x, y, color=BLUE, lw=1.5, ls=(0, (2, 2)), marker="o", ms=6, mec=SURF,
                    mew=1.5, alpha=.7, zorder=3, label="MiSTR S6+S3, 1 season / window")
            ax.plot(*fc, "s", color=INK2, ms=8, mec=SURF, mew=2, zorder=3,
                    label="fixed S8Tmon (+50 ep)")
        ax.plot(*td, "D", color=AQUA, ms=8, mec=SURF, mew=2, zorder=4,
                label="vid-TLDR S8Tmon best (+50 ep)")
        ax.plot(*a2, "^", color=YELLOW, ms=10, mec=SURF, mew=2, zorder=4,
                label="2 seasons, attention top-2 (q 1/8)")
        ax.plot(*an, "*", color=ORANGE, ms=16, mec=SURF, mew=1.5, zorder=5,
                label="2 seasons, anchor (q 1/8)")
        if k == 1:
            for w, h in JOINT.items():
                ax.plot(*pt(h), "x", color="#a3a29d", ms=7, mew=1.8, zorder=2)
                ax.annotate(w, pt(h), xytext=(7, -3), textcoords="offset points",
                            fontsize=8, color=INK2)
            ax.plot([], [], "x", color="#a3a29d", ms=7, mew=1.8,
                    label="joint (window, season) scorers, q 1/4 (dropped)")
            # same-windows and same-crops arrows
            ax.annotate("", xy=a2, xytext=one[0], arrowprops=dict(arrowstyle="->", color=INK2,
                        lw=1, shrinkA=7, shrinkB=8))
            ax.annotate(f"+2nd season, same windows\n{one[0][1]:.3f} -> {a2[1]:.3f} (top-2)",
                        ((one[0][0] + a2[0]) / 2, (one[0][1] + a2[1]) / 2),
                        xytext=(8, -26), textcoords="offset points", fontsize=8.5, color=INK2)
            ax.annotate(f"anchor {an[1]:.3f}\n+{an[1] - one[1][1]:.3f} vs 1 season\nat 2x windows",
                        an, xytext=(10, 6), textcoords="offset points", fontsize=8.5, color=INK)
            ax.annotate(f"1 season, 2x windows\n{one[1][1]:.3f}", one[1], xytext=(-100, 16),
                        textcoords="offset points", fontsize=8.5, color=INK2)
            ax.annotate(f"vid-TLDR {td[1]:.3f}", td, xytext=(-30, 9), textcoords="offset points",
                        fontsize=8.5, color=INK2)
            ax.set_xlim(14, 42)
            ax.set_ylim(.553, .593)
            ax.set_title("zoom: same protocol only", color=INK, fontsize=10.5, loc="left")
        else:
            ax.set_xscale("log")
            ax.set_xlim(1.4, 220)
            ax.set_title("PASTIS, OlmoEarth tiny", color=INK, fontsize=10.5, loc="left")
            ax.add_patch(plt.Rectangle((14, .553), 28, .04, fill=False, ec=INK2, lw=.8, ls=":"))
        ax.set_xlabel("inference GMACs per sample (whole test split)")
        ax.set_ylabel("test mIoU")
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    h += [hh for hh, ll in zip(h2, l2) if ll not in l]
    l += [ll for ll in l2 if ll not in l]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.8,
               bbox_to_anchor=(.5, -.02), labelcolor=INK)
    fig.suptitle("One vs two seasons per picked window: the second season chosen by "
                 "disagreement (anchor) beats twice the windows (1 seed)",
                 color=INK, fontsize=11.5, x=.01, ha="left")
    fig.tight_layout(rect=(0, .14, 1, .96))
    out = Path("figures/twostep_tradeoff.png")
    fig.savefig(out, dpi=170, facecolor=SURF)
    print(out)


if __name__ == "__main__":
    main()
