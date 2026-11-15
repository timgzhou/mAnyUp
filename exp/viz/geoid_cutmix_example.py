"""Temporal CutMix on a monthly GEOID-Flood training series, as the flood-tracking models (trkM_*, data=monthly,
mix_p=0.5) see it (exp.geoidchange.tiletrack.MonthlyTrack).

Rows: the unaugmented S1 VV series (dB), the augmented input with the pasted boxes outlined (dashed) -- each box copies the labelled date's pixels
(VV + VH) onto another date -- and the per-timestep training target: the GEOID-Flood label on its date and inside
the pasted boxes; elsewhere the label's permanent water, dry otherwise; flood pixels ignored on dates within 40 d of
the event; the first timestep has no target (reference). Augmentation is forced on (mix_p = 1) for the figure.

mix_flood=1: boxes centred on labelled-flood px (tiletrack mix_flood=1). mix_ref=0: no pastes into the reference passes (t < REF_N = 3; tiletrack mix_ref=0); default 1 = as trained.

    python -m exp.viz.geoid_cutmix_example [split=train n=8 seed=0 mix_ref=1]   -> figures/geoidchange/cutmix_examples/
    python -m exp.viz.geoid_cutmix_example rec=EMSR275-1-4_q1 split=test seed=0
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from exp.geoidchange.tiletrack import MonthlyTrack  # noqa: E402

KP, T = 4, 8
MIX, INK, IGN = "#e8590c", "#0b0b0b", "#c8c7c2"
TCMAP = ListedColormap([IGN, "#f7f7f5", "#5cc8b8", "#2a78d6"])        # ignore, dry, permanent water, flood
plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8})


def draw(ds, i, path):
    x, days, valid, k, y, rday, yt = ds[i]
    boxes, raw = ds.mixed, ds.x_raw
    fig, ax = plt.subplots(3, T, figsize=(6.875, 3.3), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for t in range(T):
        ax[0, t].set_title("labelled date" if t == k else f"{int(round(rday[t])):+d} d", fontsize=8, pad=3,
                    color="#c0392b" if t == k else INK, fontweight="bold" if t == k else "normal")
        ax[0, t].imshow(raw[t, 0], cmap="gray", vmin=-25, vmax=0)
        ax[1, t].imshow(x[t, 0], cmap="gray", vmin=-25, vmax=0)
        a = ax[2, t]
        if t == 0:
            for sp in a.spines.values():
                sp.set_visible(False)
            a.text(0.5, 0.5, "reference\n(no target)", fontsize=7.5, color="#8a8984", style="italic",
                   ha="center", va="center", transform=a.transAxes)
        else:
            a.imshow(yt[t - 1] + 1, cmap=TCMAP, vmin=0, vmax=3, interpolation="nearest")
        for tb, y0, y1, x0, x1 in boxes:
            if tb == t:
                for r in (1, 2):
                    ax[r, t].add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec=MIX,
                                                 lw=0.9, ls=(0, (3, 1.5))))
        if not valid[t]:
            ax[0, t].set_title("invalid", fontsize=7)
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
    for r, n in enumerate(["S1 VV\n(original)", "S1 VV input\n(CutMix)", "training target"]):
        ax[r, 0].text(-0.06, 0.5, n, fontsize=8, ha="right", va="center", transform=ax[r, 0].transAxes)
    handles = [Patch(fc="#f7f7f5", ec="#9a9994", lw=0.5, label="dry"),
               Patch(fc="#5cc8b8", label="permanent water"), Patch(fc="#2a78d6", label="flood"),
               Patch(fc=IGN, label="ignored"),
               Patch(fc="none", ec=MIX, lw=0.9, ls=(0, (3, 1.5)), label="pasted from labelled date (CutMix)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7, handlelength=1.3,
               handletextpad=0.4, bbox_to_anchor=(0.55, -0.03), columnspacing=0.9)
    fig.subplots_adjust(left=0.12, right=0.995, top=0.93, bottom=0.08)
    for ext in ("pdf",):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(path, "boxes:", boxes)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    split, seed = kw.get("split", "train"), int(kw.get("seed", 0))
    MonthlyTrack.mix_p, MonthlyTrack.keep_raw = 1.0, True
    MonthlyTrack.mix_ref = kw.get("mix_ref", "1") == "1"
    MonthlyTrack.mix_flood = kw.get("mix_flood", "0") == "1"
    ds = MonthlyTrack(split, T, augment=True)
    ds.k_post = KP
    out = "figures/geoidchange/cutmix_examples" + ("" if MonthlyTrack.mix_ref else "_noref") + \
        ("_flood" if MonthlyTrack.mix_flood else "")
    os.makedirs(out, exist_ok=True)
    if "rec" in kw:
        idx = [next(i for i, r in enumerate(ds.recs) if f"{r['key']}_q{r['quad']}" == kw["rec"])]
    else:                                         # random series with >= 5 % flood and >= 2 % permanent water
        rng, idx = np.random.default_rng(seed), []
        for i in rng.permutation(len(ds)):
            yl = np.asarray(ds.Y[ds.recs[i]["rec"]])
            if (yl == 2).mean() >= .05 and (yl == 1).mean() >= .02:
                idx.append(int(i))
            if len(idx) == int(kw.get("n", 8)):
                break
    for i in idx:
        np.random.seed(seed * 1000 + i)
        r = ds.recs[i]
        draw(ds, i, f"{out}/{split}_{r['key']}_q{r['quad']}")


if __name__ == "__main__":
    main(sys.argv[1:])
