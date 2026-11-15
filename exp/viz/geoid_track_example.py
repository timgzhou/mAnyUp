"""Paper figure: one GEOID-Flood dense test series, fixed S64 vs MiSTR S64 & selected S32 vs fixed S32.

Rows: S1 VV (dB), the GEOID-Flood label (it exists for ONE date only), then each model's per-timestep 3-class
prediction with its token grid (fixed: the patch grid; MiSTR: its coarse S64 grid + the selected S32 crops in
orange). mIoU / bIoU (3-class, mean boundary IoU) against the label on its date; the best model's in bold.
Models: the monthly-trained seed-1 checkpoints of figures/geoidchange/tracking_gmac (fixed = +8-epoch controls).

All 8 timesteps are model inputs (the reference = mean of the first three); HIDE drops columns from the figure
only. The first timestep has no prediction (it is reference only).

    python -m exp.viz.geoid_track_example [rec=EMSR275-1-4_q1 q=0.125]
      -> figures/geoidchange/tracking_example.pdf            (appendix: all three models + the label row)
    python -m exp.viz.geoid_track_example compact=1 [rec=... q=...]
      -> figures/geoidchange/tracking_example_main.pdf       (main text: S1 VV with the label drawn as
         outlines on its date, and MiSTR's predictions; two rows)
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from exp.geoidchange.tiletrack import Track  # noqa: E402
from exp.viz.geoid_track3_viz import CMAP, KP, T, mbiou, miou, run, spec  # noqa: E402

HIDE = {1}                                   # timestep indices not drawn (-18 d: looks wet, confusing)
CROP, GRIDC, INK = "#e8590c", "#3d3d3a", "#0b0b0b"
plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8})


def compact(kw):
    """Two rows: S1 VV (GEOID-Flood label as class outlines on its one date) and MiSTR's predictions."""
    want, q = kw.get("rec", "EMSR275-1-4_q1"), float(kw.get("q", 0.125))
    ds = Track("test", T, three=True)
    ds.k_post = KP
    i = next(i for i, r in enumerate(ds.recs) if f"{r['key']}_q{r['quad']}" == want
             and min(ds.positions(r, T), key=lambda p: abs(p - KP)) == KP)
    m = f"trkM_64c32_q0.25_tjoint_s1@{q}@joint"
    o = run([m], ds, [i])
    x, y, rd, k = o["x"][0], o["y"][0], o["rd"][0], int(o["post"][0])
    cols = [t for t in range(T) if t not in HIDE]
    fig, ax = plt.subplots(2, len(cols), figsize=(6.875, 2.35), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    for c, t in enumerate(cols):
        a = ax[0, c]
        a.set_title("labelled date" if t == k else f"{int(round(rd[t])):+d} d", fontsize=8, pad=3,
                    color="#c0392b" if t == k else INK, fontweight="bold" if t == k else "normal")
        a.imshow(x[t, 0], cmap="gray", vmin=-25, vmax=0)
        if t == k:                                                     # the label, as class outlines
            for cls, col in ((1, "#5cc8b8"), (2, "#2a78d6")):
                a.contour((y == cls).astype(float), levels=[0.5], colors=[col], linewidths=0.7)
        a = ax[1, c]
        if t == 0:
            for sp in a.spines.values():
                sp.set_visible(False)
            a.text(0.5, 0.5, "reference only\n(no prediction)", fontsize=7.5, color="#8a8984", style="italic",
                   ha="center", va="center", transform=a.transAxes)
            continue
        p = o["preds"][m][0, t - 1]
        a.imshow(p + 1, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
        for g in range(64, p.shape[0], 64):
            a.axhline(g - .5, color=GRIDC, lw=0.25, alpha=0.5)
            a.axvline(g - .5, color=GRIDC, lw=0.25, alpha=0.5)
        bx = o["boxes"][m]
        sel = (bx["sel_b"] == 0) & (bx["sel_t"] == t)
        for yy, xx in zip(bx["win_y"][sel], bx["win_x"][sel]):
            a.add_patch(Rectangle((xx - .5, yy - .5), bx["cp"], bx["cp"], fill=False, ec=CROP, lw=0.6))
        if t == k:
            a.set_title(f"mIoU {miou(p, y):.2f}  bIoU {mbiou(p, y):.2f}", fontsize=7, pad=2)
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
    names = ["S1 VV", f"MiSTR $S_{{64}}$ & $S_{{32}}$\n{o['toks'][m][0]:.0f} tokens ({q:.1%})"]
    for r, n in enumerate(names):
        ax[r, 0].text(-0.06, 0.5, n, fontsize=8, ha="right", va="center", transform=ax[r, 0].transAxes)
    handles = [Line2D([], [], color="#2a78d6", lw=1.2, label="label: flood"),
               Line2D([], [], color="#5cc8b8", lw=1.2, label="label: permanent water"),
               Patch(fc="#f7f7f5", ec="#9a9994", lw=0.5, label="dry"),
               Patch(fc="#5cc8b8", label="permanent water"), Patch(fc="#2a78d6", label="flood"),
               Line2D([], [], color=GRIDC, lw=0.6, alpha=0.7, label="$S_{64}$ token grid"),
               Patch(fc="none", ec=CROP, lw=0.9, label="selected $S_{32}$ token")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7, handlelength=1.3,
               handletextpad=0.4, bbox_to_anchor=(0.55, -0.03), columnspacing=0.9)
    fig.subplots_adjust(left=0.15, right=0.995, top=0.9, bottom=0.1)
    for ext in ("pdf",):
        fig.savefig(f"figures/geoidchange/tracking_example_main.{ext}", dpi=300, bbox_inches="tight")
    print("figures/geoidchange/tracking_example_main.pdf", round(miou(o["preds"][m][0, k - 1], y), 3),
          round(mbiou(o["preds"][m][0, k - 1], y), 3))


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    if kw.get("compact") == "1":
        return compact(kw)
    want, q = kw.get("rec", "EMSR275-1-4_q1"), float(kw.get("q", 0.125))
    ds = Track("test", T, three=True)
    ds.k_post = KP
    i = next(i for i, r in enumerate(ds.recs) if f"{r['key']}_q{r['quad']}" == want
             and min(ds.positions(r, T), key=lambda p: abs(p - KP)) == KP)
    models = [("fixed $S_{64}$", "trkM_fix64_cont_s1"),
              ("MiSTR $S_{64}$ & $S_{32}$", f"trkM_64c32_q0.25_tjoint_s1@{q}@joint"),
              ("fixed $S_{32}$", "trkM_fix32_cont_s1")]
    o = run([m for _, m in models], ds, [i])
    x, y, rd, k = o["x"][0], o["y"][0], o["rd"][0], int(o["post"][0])
    cols = [t for t in range(T) if t not in HIDE]
    score = {m: (miou(o["preds"][m][0, k - 1], y), mbiou(o["preds"][m][0, k - 1], y)) for _, m in models}
    best = max(score, key=lambda m: score[m][0] + score[m][1])

    nr, nc = 2 + len(models), len(cols)
    fig, ax = plt.subplots(nr, nc, figsize=(6.875, nr * 0.98 + 0.45), gridspec_kw=dict(wspace=0.04, hspace=0.2))
    for c, t in enumerate(cols):
        d = int(round(rd[t]))
        ax[0, c].set_title("labelled date" if t == k else f"{d:+d} d", fontsize=8, pad=3,
                           color="#c0392b" if t == k else INK, fontweight="bold" if t == k else "normal")
        ax[0, c].imshow(x[t, 0], cmap="gray", vmin=-25, vmax=0)
        a = ax[1, c]
        if t == k:
            a.imshow(y + 1, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
        else:                                                         # no label on any other date
            for sp in a.spines.values():
                sp.set_visible(False)
            a.text(0.5, 0.5, "no label", fontsize=7.5, color="#8a8984", style="italic", ha="center", va="center",
                   transform=a.transAxes)
        for r, (lab, m) in enumerate(models):
            a = ax[2 + r, c]
            if t == 0:                                                 # reference only: no prediction
                for sp in a.spines.values():
                    sp.set_visible(False)
                if r == len(models) // 2:
                    a.text(0.5, 0.5, "reference only\n(no prediction)", fontsize=7.5, color="#8a8984",
                           style="italic", ha="center", va="center", transform=a.transAxes)
                continue
            p = o["preds"][m][0, t - 1]
            a.imshow(p + 1, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
            step = spec(m)[1]
            for g in range(step, p.shape[0], step):
                a.axhline(g - .5, color=GRIDC, lw=0.25, alpha=0.5)
                a.axvline(g - .5, color=GRIDC, lw=0.25, alpha=0.5)
            bx = o["boxes"][m]
            if bx is not None:
                sel = (bx["sel_b"] == 0) & (bx["sel_t"] == t)
                for yy, xx in zip(bx["win_y"][sel], bx["win_x"][sel]):
                    a.add_patch(Rectangle((xx - .5, yy - .5), bx["cp"], bx["cp"], fill=False, ec=CROP, lw=0.6))
            if t == k:
                mi, bi = score[m]
                a.set_title(f"mIoU {mi:.2f}  bIoU {bi:.2f}", fontsize=7, pad=2,
                            fontweight="bold" if m == best else "normal")
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
    names = ["S1 VV", "GEOID-Flood label\n(one date only)"] + [
        f"{lab}\n{o['toks'][m][0]:.0f} tokens" + (f" ({q:.1%})" if spec(m)[3] > 0 else "") for lab, m in models]
    for r, n in enumerate(names):
        ax[r, 0].set_ylabel(n, fontsize=8, rotation=0, ha="right", va="center", labelpad=4)
    # ylabel is hidden when the axis frame is off (label row / reference cells): put it as text instead
    for r in range(1, nr):
        ax[r, 0].yaxis.label.set_visible(False)
        ax[r, 0].text(-0.06, 0.5, names[r], fontsize=8, ha="right", va="center", transform=ax[r, 0].transAxes)
    handles = [Patch(fc="#f7f7f5", ec="#9a9994", lw=0.5, label="dry"),
               Patch(fc="#5cc8b8", label="permanent water"), Patch(fc="#2a78d6", label="flood"),
               Line2D([], [], color=GRIDC, lw=0.6, alpha=0.7, label="token grid"),
               Patch(fc="none", ec=CROP, lw=0.9, label="selected $S_{32}$ token")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5, handlelength=1.4,
               bbox_to_anchor=(0.55, -0.005), columnspacing=1.1)
    fig.subplots_adjust(left=0.15, right=0.995, top=0.95, bottom=0.07)
    for ext in ("pdf",):
        fig.savefig(f"figures/geoidchange/tracking_example.{ext}", dpi=300, bbox_inches="tight")
    print("figures/geoidchange/tracking_example.pdf", {m: tuple(round(v, 3) for v in s) for m, s in score.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
