"""DailyWildfireCAN look-around figures (understanding PNGs, not paper figures).

  A  all 50 input channels of one 3-day sample at day T, plus the day T+1 target
  B  the time-varying channels of that sample over its 3 input steps, plus the target
  C  gallery of test-hard samples: S2 RGB, fire state, target, and a zoom on the fire
  D  one raw tile series over consecutive days (raw h5): S2 RGB with its acquisition date,
     daily burn over the burned-so-far area, weather, NDVI

Data: data/DailyWildfireCAN (multi_temporal_samples/test_hard.tar, raw_data/fire_data/*.h5).
In the raw h5 `cumuarea` is not cumulative (it tracks the daily burn), so D accumulates
`firearea` itself.

    python -m exp.viz.dailywildfirecan_samples
"""
import glob
import io
import json
import os
import tarfile

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "data/DailyWildfireCAN"
OUT = "figures/dailywildfirecan"
LC = [f"lc{i}" for i in range(15)]
CH = (["tmax", "rh", "ws", "prec", "u10", "v10", "evi", "ndvi",
       "S2 B02", "S2 B03", "S2 B04", "S2 B08", "S2 B11", "S2 B12",
       "dem", "slope", "aspect sin", "aspect cos",
       "biomass", "closure", "prcb", "prcc", "height",
       "balsam fir", "black spruce", "douglas fir", "jack pine", "lodgepole pine",
       "ponderosa pine", "tamarack", "white/red pine"]
      + [f"landcover {i}" for i in range(15)]
      + ["HII log", "past fire (NBAC)", "burned so far (T)", "arrival time"])
assert len(CH) == 50
TIME_VARYING = [0, 1, 2, 3, 4, 5, 6, 7, 48, 49]   # + S2 RGB composite


def rgb(b04, b03, b02, scale):
    x = np.stack([b04, b03, b02], -1).astype(np.float32) * scale
    return np.clip((x / 0.3) ** (1 / 1.6), 0, 1)


def bbox(mask, pad=12, min_size=48):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    h = max(ys.max() - ys.min() + 2 * pad, xs.max() - xs.min() + 2 * pad, min_size)
    y0 = int(np.clip(cy - h // 2, 0, mask.shape[0] - h)); x0 = int(np.clip(cx - h // 2, 0, mask.shape[1] - h))
    return y0, y0 + h, x0, x0 + h


def overlay(base_rgb, burned, target):
    img = base_rgb.copy() * 0.55
    img[burned > 0] = [0.15, 0.15, 0.15]          # burned so far: dark
    img[target > 0] = [1.0, 0.25, 0.0]            # newly burned on T+1: orange
    return img


def load_samples(n_scan=1500):
    t = tarfile.open(f"{ROOT}/multi_temporal_samples/test_hard.tar")
    out = []
    for m in t:
        if not m.name.endswith(".npz"):
            continue
        s = np.load(io.BytesIO(t.extractfile(m).read()))
        out.append({k: s[k] for k in s.files} | {"name": os.path.basename(m.name)})
        if len(out) == n_scan:
            break
    return out


def fig_all_channels(s, path):
    x = s["x"][-1].astype(np.float32); y = s["y"]
    fig, axs = plt.subplots(6, 9, figsize=(18, 12.4))
    for i, ax in enumerate(axs.flat):
        ax.set_xticks([]); ax.set_yticks([])
        if i < 50:
            v = x[i]; lo, hi = np.percentile(v, [1, 99])
            ax.imshow(v, cmap="gray" if i < 31 or i > 45 else "Greens", vmin=lo, vmax=hi if hi > lo else lo + 1)
            ax.set_title(f"{i}: {CH[i]}", fontsize=8)
        elif i == 50:
            ax.imshow(rgb(x[10], x[9], x[8], 1.0)); ax.set_title("S2 RGB (8-10)", fontsize=8)
        elif i == 51:
            ax.imshow(y, cmap="Oranges"); ax.set_title(f"TARGET new burn T+1 ({int(y.sum())} px)", fontsize=8, color="C1")
        else:
            ax.axis("off")
    yr, mo, d = s["fire_date"]
    fig.suptitle(f"DailyWildfireCAN 3-day sample {s['name']}, all 50 channels at day T ({yr}-{mo:02d}-{d:02d}, "
                 f"lon/lat {s['coords'][0]:.2f}/{s['coords'][1]:.2f}, S2 age {s['delta_t'][-1]} d); 256x256 px at 90 m",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_time_channels(s, path):
    x = s["x"].astype(np.float32); y = s["y"]; T = x.shape[0]
    rows = TIME_VARYING + ["rgb"]
    fig, axs = plt.subplots(T, len(rows) + 1, figsize=(2.0 * (len(rows) + 1), 2.2 * T))
    for c, ch in enumerate(rows):
        v = x[:, ch] if ch != "rgb" else None
        lo, hi = (np.percentile(v, [1, 99]) if v is not None else (0, 1))
        for t in range(T):
            ax = axs[t, c]; ax.set_xticks([]); ax.set_yticks([])
            if ch == "rgb":
                ax.imshow(rgb(x[t, 10], x[t, 9], x[t, 8], 1.0))
                name = f"S2 RGB (age {s['delta_t'][t]} d)"
            else:
                ax.imshow(v[t], cmap="magma" if ch >= 48 else "viridis", vmin=lo, vmax=hi if hi > lo else lo + 1)
                name = CH[ch]
            ax.set_title(name, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"step {t} (doy {s['positions'][t]})", fontsize=9)
    for t in range(T):
        ax = axs[t, -1]; ax.set_xticks([]); ax.set_yticks([])
        if t == T - 1:
            ax.imshow(y, cmap="Oranges"); ax.set_title("TARGET T+1", fontsize=8, color="C1")
        else:
            ax.axis("off")
    fig.suptitle(f"{s['name']}: time-varying channels over the 3 input steps (shared colour scale per channel; "
                 f"the other 40 channels are static)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_gallery(samples, path):
    cols = ["S2 RGB (T)", "burned so far T-2/T-1/T", "arrival time (T)", "TARGET new burn T+1",
            "overlay", "overlay zoom"]
    fig, axs = plt.subplots(len(samples), len(cols), figsize=(2.6 * len(cols), 2.7 * len(samples)))
    for r, s in enumerate(samples):
        x = s["x"].astype(np.float32); y = s["y"]
        base = rgb(x[-1, 10], x[-1, 9], x[-1, 8], 1.0)
        burn = np.stack([x[0, 48], x[1, 48], x[2, 48]], -1)          # R/G/B = T-2 / T-1 / T
        ov = overlay(base, x[-1, 48], y)
        y0, y1, x0, x1 = bbox((x[-1, 48] > 0) | (y > 0))
        imgs = [base, burn, x[-1, 49], y, ov, ov[y0:y1, x0:x1]]
        for c, im in enumerate(imgs):
            ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(im, cmap="magma" if c == 2 else ("Oranges" if c == 3 else None), interpolation="nearest")
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        yr, mo, d = s["fire_date"]
        axs[r, 0].set_ylabel(f"{yr}-{mo:02d}-{d:02d}\ntarget {int(y.sum())} px\nburned {int(x[-1, 48].sum())} px\n"
                             f"S2 age {s['delta_t'][-1]} d", fontsize=8)
    fig.suptitle("Test-hard 3-day samples. Overlay: dark = burned up to T, orange = newly burned on T+1 (target)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def pick_raw_series():
    best = None
    for p in sorted(glob.glob(f"{ROOT}/raw_data/fire_data/*.h5")):
        f = h5py.File(p)
        for t in f:
            dd = f[t]["days"]
            active = sum(int(dd[k]["features"]["firearea"][:].sum() > 20) for k in dd)
            if best is None or active > best[2]:
                best = (p, t, active)
    return best


def fig_raw_series(path, n_days=12):
    p, tile, _ = pick_raw_series()
    f = h5py.File(p); g = f[tile]; dd = g["days"]
    ks = sorted(dd, key=lambda k: dd[k].attrs["DOB"])
    fire = [dd[k]["features"]["firearea"][:] for k in ks]
    start = int(np.argmax([m.sum() > 0 for m in fire]))
    ks, fire = ks[start:start + n_days], fire[start:start + n_days]
    cum = np.cumsum(np.stack(fire), 0) > 0
    zoom = bbox(cum[-1], pad=16, min_size=64)
    rows = ["S2 RGB (latest)", "burn: dark so far, orange today", "zoom", "tmax", "wind speed + dir",
            "rh", "prec", "ndvi"]
    fig, axs = plt.subplots(len(rows), len(ks), figsize=(1.9 * len(ks), 1.95 * len(rows)))
    feats = {v: np.stack([dd[k]["features"][v][:] for k in ks]) for v in ["tmax", "ws", "rh", "prec", "ndvi", "u10", "v10"]}
    for c, k in enumerate(ks):
        d = dd[k]; sat = d["satellite"] if "satellite" in d else None
        if sat is not None:
            base = rgb(sat["s2_b04"][:], sat["s2_b03"][:], sat["s2_b02"][:], 1e-4)
            acq = ",".join(sorted({m["acquisition_date"][5:] for m in json.loads(sat.attrs["cloud_cover_stats"])}))
        else:
            base = np.zeros((256, 256, 3)); acq = "none"
        prev = cum[c - 1] if c else np.zeros_like(cum[0])
        ov = overlay(base, prev, fire[c])
        y0, y1, x0, x1 = zoom
        panels = [base, ov, ov[y0:y1, x0:x1]]
        for r in range(len(rows)):
            ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([])
            if r < 3:
                ax.imshow(panels[r], interpolation="nearest")
            else:
                v = {"tmax": "tmax", "wind speed + dir": "ws", "rh": "rh", "prec": "prec", "ndvi": "ndvi"}[rows[r]]
                lo, hi = np.nanpercentile(feats[v], [1, 99])
                ax.imshow(feats[v][c], cmap="viridis", vmin=lo, vmax=hi if hi > lo else lo + 1e-6)
                if v == "ws":
                    u, w = feats["u10"][c].mean(), feats["v10"][c].mean()
                    ax.arrow(128, 128, 60 * u / (np.hypot(u, w) + 1e-6), -60 * w / (np.hypot(u, w) + 1e-6),
                             color="w", width=4)
            if c == 0:
                ax.set_ylabel(rows[r], fontsize=8)
        axs[0, c].set_title(f"doy {int(d.attrs['DOB'])}\nS2 {acq}\nburn {int(fire[c].sum())} px", fontsize=7)
    fig.suptitle(f"Raw daily series {os.path.basename(p)} {tile} ({len(ks)} consecutive days, 256x256 px at 90 m). "
                 f"Weather is ERA5-Land (9 km), so it is near-constant over a tile", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    samples = load_samples()
    by_target = sorted(samples, key=lambda s: -int(s["y"].sum()))
    ex = by_target[len(by_target) // 10]                  # a clearly spreading but not extreme fire
    fig_all_channels(ex, f"{OUT}/A_all_channels.png")
    fig_time_channels(ex, f"{OUT}/B_time_channels.png")
    rng = np.random.default_rng(0)
    nonempty = [s for s in samples if s["y"].sum() > 0]
    pick = [by_target[5], by_target[len(by_target) // 20]] + list(rng.choice(nonempty, 3, replace=False)) \
        + [next(s for s in samples if s["y"].sum() == 0)]
    fig_gallery(pick, f"{OUT}/C_gallery.png")
    fig_raw_series(f"{OUT}/D_raw_series.png")
    print("wrote", sorted(glob.glob(f"{OUT}/*.png")))


if __name__ == "__main__":
    main()
