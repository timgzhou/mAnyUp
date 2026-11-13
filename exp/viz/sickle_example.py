"""SICKLE (WACV 2024, Cauvery delta paddy) toy set: one season of S2 / S1 over a surveyed plot, with the agricultural
event dates (sowing, transplanting, harvest) and the per-plot yield.

Data: data/sickle_toy/{images/{S2,S1,L8}/npy/<uid>/*.npz, masks/{3m,10m,30m}/<uid>.tif, sickle_dataset_tabular.csv}.
Mask bands (10 m, 33 x 33): 0 plot id, 1 paddy flag, 2 sowing day, 3 transplanting day, 4 harvest day, 5 yield
share = plot yield (kg/acre) / plot pixels, so plot yield = sum over the plot's pixels; days are 1-indexed from the first day of the season's start month (STANDARD_SEASON, e.g. sep-feb).

    python -m exp.viz.sickle_example [uid=2210]      -> figures/sickle/example_<uid>.png
    python -m exp.viz.sickle_example profiles        -> figures/sickle/profiles.png (all yield plots, aligned)
"""
import csv
import datetime as dt
import os
import sys

import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

D, OUT = "data/sickle_toy", "figures/sickle"
MON = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
EV = [("sowing", 2, "#2f9e44"), ("transplanting", 3, "#1971c2"), ("harvest", 4, "#e8590c")]
INK, MUTED = "#0b0b0b", "#8a8984"
CLOUD = (3, 8, 9, 10)                                     # SCL: cloud shadow, cloud medium / high, cirrus
plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 7})


def rows():
    return {r["UNIQUE_ID"]: r for r in csv.DictReader(open(f"{D}/sickle_dataset_tabular.csv"))}


def season_start(r):
    return dt.date(int(float(r["YEAR"])), MON[r["STANDARD_SEASON"].split("-")[0]], 1)


def fit(a, n=33):
    """exports are off by a pixel (33x34, 34x33) or cut at swath edges (33x9): crop / zero-pad to n x n."""
    o = np.zeros((n, n), a.dtype)
    h, w = min(n, a.shape[0]), min(n, a.shape[1])
    o[:h, :w] = a[:h, :w]
    return o


def up(a, f=2):                                            # 20 m band -> 10 m grid (nearest)
    return fit(np.repeat(np.repeat(a, f, 0), f, 1))


def load_s2(uid):
    """{date: (rgb 33x33x3 reflectance, ndvi, clear mask)}; of duplicate tiles per date keep the most valid one."""
    best = {}
    for f in sorted(os.listdir(f"{D}/images/S2/npy/{uid}")):
        z = np.load(f"{D}/images/S2/npy/{uid}/{f}")
        d = dt.datetime.strptime(f[:8], "%Y%m%d").date()
        B = {b: fit(z[b]) for b in ("B2", "B3", "B4", "B8")}
        valid = B["B4"] > 0
        if valid.mean() <= best.get(d, (None, -1))[1]:
            continue
        scl = up(z["SCL"])
        clear = valid & ~np.isin(scl, CLOUD) & (scl > 0)
        rgb = np.stack([B["B4"], B["B3"], B["B2"]], -1) / 1e4
        ndvi = (B["B8"] - B["B4"]) / np.maximum(B["B8"] + B["B4"], 1e-6)
        best[d] = ((rgb, ndvi, clear), valid.mean())
    return {d: v[0] for d, v in sorted(best.items())}


def load_s1(uid):
    out = {}
    for f in sorted(os.listdir(f"{D}/images/S1/npy/{uid}")):
        z = np.load(f"{D}/images/S1/npy/{uid}/{f}")
        d = dt.datetime.strptime(f.split("_")[4][:8], "%Y%m%d").date()
        vv, vh = fit(z["VV"]), fit(z["VH"])
        if (vv != 0).mean() > .9:
            out.setdefault(d, (vv, vh))
    return dict(sorted(out.items()))                       # files sort S1A before S1B, not by date


def plot_px(m, r):
    return (m[0] == float(r["PLOT_ID"])) & (m[5] > 0)


def profiles_of(uid, r, m):
    """per-acquisition plot means: day since season start, NDVI (clear only), VV, VH."""
    s0, px = season_start(r), plot_px(m, r)
    s2 = [((d - s0).days + 1, nd[px & cl].mean() if (px & cl).sum() >= max(1, px.sum() // 2) else np.nan)
          for d, (_, nd, cl) in load_s2(uid).items()]
    s1 = [((d - s0).days + 1, vv[px].mean(), vh[px].mean()) for d, (vv, vh) in load_s1(uid).items()]
    return np.array(s2, float), np.array(s1, float)


def example(uid, ncol=10):
    r = rows()[uid]
    m = np.stack([fit(b) for b in tifffile.imread(f"{D}/masks/10m/{uid}.tif")])
    s0, px = season_start(r), plot_px(m, r)
    ev = {n: int(m[b][px].max()) for n, b, _ in EV}
    s2, s1 = load_s2(uid), load_s1(uid)
    d2, d1 = list(s2), list(s1)
    pick = lambda ds: [ds[i] for i in np.unique(np.linspace(0, len(ds) - 1, ncol).round().astype(int))]  # noqa: E731
    p2, p1 = pick(d2), pick(d1)
    a2, a1 = profiles_of(uid, r, m)

    fig = plt.figure(figsize=(6.875, 4.6))
    gs = fig.add_gridspec(4, ncol + 1, height_ratios=[1, 1, .15, 1.55], width_ratios=[1] * ncol + [1.25],
                          wspace=.05, hspace=.12, left=.07, right=.955, top=.9, bottom=.08)
    yy, xx = np.nonzero(px)
    for row, (ds, kind) in enumerate([(p2, "S2"), (p1, "S1")]):
        for c, d in enumerate(ds):
            a = fig.add_subplot(gs[row, c])
            if kind == "S2":
                rgb, _, cl = s2[d]
                a.imshow(np.clip(rgb / .25, 0, 1) ** .8)
                frac = 1 - cl.mean()
                tag = f"{(d - s0).days + 1:d}" + (f"\n{frac:.0%} cloud" if frac > .2 else "\n")
            else:
                a.imshow(s1[d][0], cmap="gray", vmin=-22, vmax=-2)
                tag = f"{(d - s0).days + 1:d}"
            a.contour(px.astype(float), levels=[.5], colors="#ffd43b", linewidths=.6)
            a.set_title(tag, fontsize=5.5, pad=1.5, color=INK, linespacing=.95)
            a.set_xticks([]), a.set_yticks([])
            if c == 0:
                a.set_ylabel("S2 RGB" if kind == "S2" else "S1 VV", fontsize=7)
        if row == 0:
            fig.text(.07, .945, f"day since {s0:%-d %b %Y} (season {r['STANDARD_SEASON']})", fontsize=6,
                     color=MUTED, va="bottom")
    # label column: yield + transplanting day
    for row, (b, name, cmap) in enumerate([(5, "yield (kg/acre)", "YlGn"), (3, "transplanting day", "Blues")]):
        a = fig.add_subplot(gs[row, ncol])
        if b == 5:                                       # per-pixel share -> plot yield
            v = np.full(m[0].shape, np.nan)
            for pid in np.unique(m[0][m[5] > 0]):
                q = (m[0] == pid) & (m[5] > 0)
                v[q] = m[5][q].sum()
            im = a.imshow(v, cmap=cmap, vmin=0, vmax=np.nanmax(v))
        else:
            v = np.where(m[b] > 0, m[b], np.nan)
            im = a.imshow(v, cmap=cmap, vmin=np.nanmin(v) - 20, vmax=np.nanmax(v) + 5)
        a.contour(px.astype(float), levels=[.5], colors="#ffd43b", linewidths=.6)
        a.set_title(name, fontsize=5.5, pad=1.5)
        a.set_xticks([]), a.set_yticks([])
        cb = fig.colorbar(im, ax=a, fraction=.08, pad=.03)
        cb.ax.tick_params(labelsize=4.5, length=1.5, pad=1)
    # temporal profiles in the plot
    ax = fig.add_subplot(gs[3, :ncol])
    ok = ~np.isnan(a2[:, 1])
    ax.plot(a2[ok, 0], a2[ok, 1], "-o", color="#2f9e44", ms=2.5, lw=1.2, label="S2 NDVI (clear)")
    ax.plot(a2[~ok, 0], np.full((~ok).sum(), -.05), "x", color=MUTED, ms=3, mew=.7, label="S2 cloudy")
    ax.set_ylabel("NDVI"), ax.set_ylim(-.1, 1), ax.set_xlabel("day since season start")
    bx = ax.twinx()
    bx.plot(a1[:, 0], a1[:, 1], "-s", color="#495057", ms=2.2, lw=1, label="S1 VV")
    bx.plot(a1[:, 0], a1[:, 2], "--s", color="#adb5bd", ms=2.2, lw=1, label="S1 VH")
    bx.set_ylabel("backscatter (dB)")
    for n, _, c in EV:
        ax.axvline(ev[n], color=c, lw=1, ls=":")
        ax.text(ev[n], 1.01, n, color=c, fontsize=6, ha="center", va="bottom", transform=ax.get_xaxis_transform())
    h = ax.get_legend_handles_labels()[0] + bx.get_legend_handles_labels()[0]
    ax.legend(handles=h, loc="upper left", fontsize=5.5, frameon=False, ncol=4, bbox_to_anchor=(0, .99))
    for s in ("top",):
        ax.spines[s].set_visible(False), bx.spines[s].set_visible(False)
    ax.set_xlim(0, max(a2[:, 0].max(), a1[:, 0].max()) + 3)
    fig.suptitle(f"SICKLE {uid}: plot {int(float(r['PLOT_ID']))}, {r['CROP']} {r['VARIETY']}, {float(r['AREA']):g} acre, "
                 f"yield {float(r['YIELD']):g} kg/acre, {int(px.sum())} px (yellow outline)", fontsize=7.5, y=.995)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/example_{uid}.png", dpi=300)
    plt.close(fig)
    print(f"{OUT}/example_{uid}.png", {k: v for k, v in ev.items()}, "S2", len(d2), "S1", len(d1))


def profiles():
    """every paddy plot with yield: NDVI and VV against days since transplanting, coloured by yield."""
    R = rows()
    us = [u for u, r in R.items() if float(r["YIELD"]) > 0]
    ys = np.array([float(R[u]["YIELD"]) for u in us])
    norm = plt.Normalize(np.percentile(ys, 5), np.percentile(ys, 95))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 2, figsize=(6.875, 2.4), gridspec_kw=dict(wspace=.28))
    hv, pts = [], ([], [])
    for u, y in zip(us, ys):
        r = R[u]
        m = np.stack([fit(b) for b in tifffile.imread(f"{D}/masks/10m/{u}.tif")])
        px = plot_px(m, r)
        tp, hv_ = m[3][px].max(), m[4][px].max()
        hv.append(hv_ - tp)
        a2, a1 = profiles_of(u, r, m)
        ok = ~np.isnan(a2[:, 1])
        c = cmap(norm(y))
        ax[0].plot(a2[ok, 0] - tp, a2[ok, 1], "-", color=c, lw=.5, alpha=.45, marker="o", ms=1)
        ax[1].plot(a1[:, 0] - tp, a1[:, 1], "-", color=c, lw=.5, alpha=.45, marker="o", ms=1)
        pts[0].append(np.c_[a2[ok, 0] - tp, a2[ok, 1]]), pts[1].append(np.c_[a1[:, 0] - tp, a1[:, 1]])
    for a, p in zip(ax, pts):
        p = np.concatenate(p)
        e = np.arange(-60, 171, 10)
        b = np.digitize(p[:, 0], e)
        med = [(e[i - 1] + 5, np.median(p[b == i, 1])) for i in range(1, len(e)) if (b == i).sum() >= 5]
        med = np.array(med)
        a.plot(med[:, 0], med[:, 1], color=INK, lw=1.6, label="median (10-day bins)")
        a.legend(loc="lower left", fontsize=5.5, frameon=False)
    for a, yl in zip(ax, ["S2 NDVI in plot (clear dates)", "S1 VV in plot (dB)"]):
        a.axvline(0, color="#1971c2", lw=1, ls=":")
        a.axvspan(np.min(hv), np.max(hv), color="#e8590c", alpha=.08, lw=0)
        a.text(0, 1.01, "transplanting", color="#1971c2", fontsize=6, ha="center", va="bottom",
               transform=a.get_xaxis_transform())
        a.text(np.median(hv), 1.01, "harvest range", color="#e8590c", fontsize=6, ha="center", va="bottom",
               transform=a.get_xaxis_transform())
        a.set_xlabel("days since transplanting"), a.set_ylabel(yl)
        a.spines["top"].set_visible(False), a.spines["right"].set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=.03, pad=.02)
    cb.set_label("yield (kg/acre)", fontsize=6.5), cb.ax.tick_params(labelsize=5.5)
    fig.suptitle(f"SICKLE toy: {len(us)} paddy plots with yield, aligned at transplanting", fontsize=7.5, y=1.0)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{OUT}/profiles.png", len(us), "plots; harvest - transplant days", np.min(hv), np.median(hv), np.max(hv))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if "profiles" in sys.argv[1:]:
        profiles()
    else:
        example(kw.get("uid", "2210"))
