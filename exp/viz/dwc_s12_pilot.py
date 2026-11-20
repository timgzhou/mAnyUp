"""DailyWildfireCAN S1/S2 pilot (exp.wildfire.fetch_s12): per tile-year stats + an alignment figure.

Stats: S2 dates kept / candidates, clear share, S1 passes, file size, and how the burn falls
between the kept S2 dates: share of burned pixels burning before the first date, between each
consecutive pair, after the last (a "between acquisitions" label needs the middle shares).
Figure (understanding PNG): per tile, S2 RGB and NBR change at the first (pre-fire) and last date,
with the burned-by-last-date label (90 m) outlined, plus the burn-day map.

    python -m exp.viz.dwc_s12_pilot [--dir data/DailyWildfireCAN-S12-pilot]
"""
import argparse
import datetime as dt
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures/dailywildfirecan"


def doy(s):
    d = dt.date.fromisoformat(s)
    return d.timetuple().tm_yday


def rgb(b10):
    x = b10[[2, 1, 0]].astype(np.float32) / 10000
    return np.clip((x.transpose(1, 2, 0) / 0.3) ** (1 / 1.6), 0, 1)


def nbr(b10, b20):
    nir = b10[3].astype(np.float32)
    sw = np.kron(b20[5].astype(np.float32), np.ones((2, 2)))[:nir.shape[0], :nir.shape[1]]
    return (nir - sw) / (nir + sw + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/DailyWildfireCAN-S12-pilot")
    a = ap.parse_args()
    fs = sorted(glob.glob(f"{a.dir}/*.npz"))
    rows, show = [], []
    for f in fs:
        z = np.load(f)
        bd = z["burn_doy"].astype(int)
        burned = bd[bd > 0]
        days = [doy(t) for t in z["s2_time"]]
        edges = [-1] + days + [10 ** 4]
        shares = [((burned > lo) & (burned <= hi)).mean() for lo, hi in zip(edges[:-1], edges[1:])]
        rows.append(dict(name=os.path.basename(f)[:-4], crop=f"{z['crop'][2]}x{z['crop'][3]}",
                         km2=burned.size * 0.0081, s2=len(days), cand=len(z["s2_candidates"]),
                         clear=np.round(z["s2_clear"], 2), s1=len(z["s1_time"]),
                         before=shares[0], between=sum(shares[1:-1]), after=shares[-1],
                         intervals=sum(s > 0.02 for s in shares[1:-1]), mb=os.path.getsize(f) / 1e6,
                         area_km2=z["crop"][2] * z["crop"][3] * 0.0081))
        if len(days) >= 2:
            show.append((f, z))
    print(f"{'tile-year':22s} {'crop':>8s} {'burn km2':>8s} {'S2':>5s} {'S1':>3s} {'before':>6s} {'between':>7s} "
          f"{'after':>5s} {'intv>2%':>7s} {'MB':>5s}  clear")
    for r in rows:
        print(f"{r['name']:22s} {r['crop']:>8s} {r['km2']:8.1f} {r['s2']:2d}/{r['cand']:<2d} {r['s1']:3d} "
              f"{r['before']:6.2f} {r['between']:7.2f} {r['after']:5.2f} {r['intervals']:7d} {r['mb']:5.0f}  {[float(f"{c:.2f}") for c in r["clear"]]}")
    mb = np.array([r["mb"] for r in rows]); ar = np.array([r["area_km2"] for r in rows])
    print(f"\n{len(rows)} tile-years: median S2 {np.median([r['s2'] for r in rows]):.0f} dates, S1 "
          f"{np.median([r['s1'] for r in rows]):.0f} passes; burn captured between dates (median) "
          f"{np.median([r['between'] for r in rows]):.2f}; {mb.sum() / 1e3:.2f} GB total, {np.median(mb):.0f} MB median, "
          f"{mb.sum() / ar.sum():.2f} MB per km2 of crop")

    os.makedirs(OUT, exist_ok=True)
    show = show[:8]
    fig, axs = plt.subplots(len(show), 5, figsize=(16, 3.2 * len(show)), squeeze=False)
    for r_, (f, z) in enumerate(show):
        bd = z["burn_doy"].astype(int)
        d0, d1 = doy(z["s2_time"][0]), doy(z["s2_time"][-1])
        lab = np.kron(((bd > 0) & (bd <= d1)).astype(float), np.ones((9, 9)))
        n0, n1 = nbr(z["s2_10"][0], z["s2_20"][0]), nbr(z["s2_10"][-1], z["s2_20"][-1])
        panels = [(rgb(z["s2_10"][0]), f"S2 {z['s2_time'][0]} (first)"),
                  (rgb(z["s2_10"][-1]), f"S2 {z['s2_time'][-1]} (last)"),
                  (n0 - n1, "dNBR first - last"),
                  (np.where(bd > 0, bd, np.nan), "burn day (90 m)"),
                  (z["s1"][-1, 1] / 100 if len(z["s1"]) else np.zeros((9, 9)), f"S1 VH {z['s1_time'][-1] if len(z['s1']) else ''}")]
        for c, (im, title) in enumerate(panels):
            ax = axs[r_, c]; ax.set_xticks([]); ax.set_yticks([])
            if c == 2:
                ax.imshow(im, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
            elif c == 3:
                ax.imshow(im, cmap="plasma", interpolation="nearest")
            elif c == 4:
                v = im[im > -300] if (im > -300).any() else np.array([0, 1])
                ax.imshow(np.where(im > -300, im, np.nan), cmap="gray", vmin=np.percentile(v, 2), vmax=np.percentile(v, 98))
            else:
                ax.imshow(im)
            if c in (1, 2, 4):
                ax.contour(lab[:im.shape[0], :im.shape[1]], levels=[0.5], colors="yellow", linewidths=0.7)
            ax.set_title(title, fontsize=8)
        axs[r_, 0].set_ylabel(os.path.basename(f)[:-4] + f"\nburn {z['burn_span'][0][5:]}..{z['burn_span'][1][5:]}", fontsize=8)
    fig.suptitle("DailyWildfireCAN S1/S2 pilot: yellow = burned (CFSDS, 90 m) by the last S2 date", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/E_s12_pilot_alignment.png", dpi=100)
    print("wrote", f"{OUT}/E_s12_pilot_alignment.png")


if __name__ == "__main__":
    main()
