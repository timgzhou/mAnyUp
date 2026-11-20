"""DailyWildfireCAN S1/S2 series (exp.wildfire.fetch_s12) next to their burn labels: short, median and
long series (number of S2 dates), to judge how hard / reasonable "burned between acquisitions" is.

Per sample one PNG (understanding figure), one column per S2 date, wrapped:
  row 1  S2 RGB; yellow = burned before the previous date, red = newly burned since the previous date
  row 2  dNBR (NBR at the pixel's last clear view - NBR this date; burn -> positive), non-clear greyed
  row 3  label: grey = burned before the previous date, red = burned in (previous date, this date]
Column title: date, SCL clear share, new burn in km2. Label = CFSDS burn day (90 m).

    python -m exp.viz.dwc_s12_series [--per 2] [--seed 0]
"""
import argparse
import datetime as dt
import glob
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp.wildfire import fetch_s12 as F

DIR = "data/DailyWildfireCAN-S12"
OUT = "figures/dailywildfirecan/series"
CLEAR = np.array(F.CLEAR)
WRAP, MAXPX = 11, 320


def doy(s):
    return dt.date.fromisoformat(s).timetuple().tm_yday


def pick(per, seed):
    split = {f"{t}_{y}": sp for (t, y), sp in F.todo_all()}
    meta = []
    for f in sorted(glob.glob(f"{DIR}/*.npz")):
        with np.load(f) as z:
            n, km2 = len(z["s2_time"]), (z["burn_doy"] > 0).sum() * 0.0081
        meta.append((f, n, km2))
    big = [m for m in meta if m[2] >= 10]          # visible burns only
    med = int(np.median([m[1] for m in meta]))
    buckets = {"short": [m for m in big if m[1] <= 6],
               "median": [m for m in big if abs(m[1] - med) <= 1],
               "long": [m for m in big if m[1] == 32]}
    rng = random.Random(seed)
    out = []
    for name, ms in buckets.items():
        print(f"{name}: {len(ms)} tile-years with >= 10 km2 burned (median S2 dates {med})")
        for f, n, km2 in rng.sample(ms, min(per, len(ms))):
            out.append((name, f, split[os.path.basename(f)[:-4]], n, km2))
    return out


def draw(name, f, split, i):
    z = np.load(f)
    bd = z["burn_doy"].astype(int)
    h, w = bd.shape
    k = max(1, int(np.ceil(max(9 * h, 9 * w) / MAXPX)))
    r10, c10 = np.arange(0, 9 * h, k), np.arange(0, 9 * w, k)
    r20, c20 = np.minimum(r10 // 2, z["s2_20"].shape[2] - 1), np.minimum(c10 // 2, z["s2_20"].shape[3] - 1)
    lab = bd[r10 // 9][:, c10 // 9]                 # burn day at display resolution
    times = list(z["s2_time"]); days = [doy(t) for t in times]
    D = len(times)
    nrow = int(np.ceil(D / WRAP))
    fig, axs = plt.subplots(3 * nrow, WRAP, figsize=(1.7 * WRAP, 1.75 * 3 * nrow * h / w + 0.6 * nrow),
                            squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    S10 = z["s2_10"][:, :, r10][:, :, :, c10].astype(np.float32)   # each npz access decompresses the whole array
    S20 = z["s2_20"][:, :, r20][:, :, :, c20].astype(np.float32)
    SCL = z["scl"][:, r20][:, :, c20]
    clr = z["s2_clear"]
    prev_nbr, prev_day = None, -1
    for d in range(D):
        b10, b20, scl = S10[d], S20[d], SCL[d]
        rgb = np.clip((b10[[2, 1, 0]].transpose(1, 2, 0) / 10000 / 0.3) ** (1 / 1.6), 0, 1)
        nbr = (b10[3] - b20[5]) / (b10[3] + b20[5] + 1e-6)
        nbr[~np.isin(scl, CLEAR) | (b10[3] == 0)] = np.nan
        old = (lab > 0) & (lab <= prev_day)
        new = (lab > max(prev_day, 0)) & (lab <= days[d])
        R, C = 3 * (d // WRAP), d % WRAP
        a = axs[R, C]; a.axis("on"); a.set_xticks([]); a.set_yticks([])
        a.imshow(rgb)
        for m, col in ((old, "yellow"), (new, "red")):
            if m.any():
                a.contour(m.astype(float), levels=[0.5], colors=col, linewidths=0.6)
        a.set_title(f"{times[d][5:]}  clr {clr[d]:.2f}\nnew {new.sum() * k * k * 1e-4:.1f} km²", fontsize=7)
        a = axs[R + 1, C]; a.axis("on"); a.set_xticks([]); a.set_yticks([])
        a.set_facecolor("0.6")
        if prev_nbr is not None:
            a.imshow(prev_nbr - nbr, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        ok = ~np.isnan(nbr)
        a = axs[R + 2, C]; a.axis("on"); a.set_xticks([]); a.set_yticks([])
        lv = np.zeros(lab.shape + (3,)) + 1.0
        lv[old] = 0.55; lv[new] = (0.85, 0.1, 0.1)
        a.imshow(lv)
        prev_nbr = nbr.copy() if prev_nbr is None else np.where(ok, nbr, prev_nbr)   # last clear view per pixel
        prev_day = days[d]
    for r in range(nrow):
        for j, t in enumerate(("S2 RGB", "dNBR vs last clear", "label")):
            if axs[3 * r + j, 0].axison:
                axs[3 * r + j, 0].set_ylabel(t, fontsize=8)
    bdn = bd[bd > 0]
    before = (bdn <= days[0]).mean(); after = (bdn > days[-1]).mean()
    fig.suptitle(f"{name} series: {os.path.basename(f)[:-4]} ({split}), {D} S2 dates, {len(z['s1_time'])} S1 passes, "
                 f"burn {z['burn_span'][0]}..{z['burn_span'][1]}, {bdn.size * 0.0081:.0f} km² burned "
                 f"({before:.0%} before first date, {after:.0%} after last); crop {9 * h * 10 / 1e3:.1f} x "
                 f"{9 * w * 10 / 1e3:.1f} km", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{name}_{i}_{os.path.basename(f)[:-4]}.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seen = {}
    for name, f, split, n, km2 in pick(a.per, a.seed):
        seen[name] = seen.get(name, -1) + 1
        draw(name, f, split, seen[name])


if __name__ == "__main__":
    main()
