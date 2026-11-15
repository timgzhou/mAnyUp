"""Check the fetched GRD stacks (data/GEOID-Flood-series-grd) against GEOID's own s1grd post:
every file loads; per chip, the scene at GEOID's post time vs GEOID's raster (NCC at zero
offset, best integer offset within +-3 px, median dB bias over pixels both have); dates with
> 90% coverage per chip.

    python -m exp.geoidflood.check_grd
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from exp.geoidflood.cdse_grd import OUT, decode, scene_time
from manyup.data.datasets.geoidflood import DEFAULT_ROOT, ChipSelection

R = 3


def offset(a, g):
    best = (-2.0, 0, 0)
    gc = g[R:-R, R:-R]
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            ac = a[R + dy:a.shape[0] - R + dy, R + dx:a.shape[1] - R + dx]
            v = float(np.corrcoef(ac.ravel(), gc.ravel())[0, 1])
            if v > best[0]:
                best = (v, dy, dx)
    return best


def main():
    idx = json.loads((Path(DEFAULT_ROOT) / f"chip_index_{ChipSelection(64).key}.json").read_text())
    bad, rows, full = [], [], []
    files = sorted(OUT.glob("*/*.npz"))
    for f in files:
        try:
            z = np.load(f)
            data, scenes, chips = z["data"], z["scenes"], z["chips"]
            y0, x0 = int(z["y0"]), int(z["x0"])
        except Exception as e:  # noqa: BLE001
            bad.append((str(f), str(e)[:80]))
            continue
        tile = chips[0].split("@")[0]
        gfile = idx["tiles"][tile]["post"]
        pt = scene_time(gfile)
        j = [i for i, s in enumerate(scenes) if s and
             abs((dt.datetime.fromisoformat(str(s).replace("Z", "")) - pt).total_seconds()) < 600]
        with rasterio.open(gfile) as r:
            for c in chips:
                row, col = map(int, c.split("@r")[1].split("c"))
                cov = (data[:, 0, row - y0:row - y0 + 64, col - x0:col - x0 + 64] > 0).mean((1, 2))
                full.append(int((cov > 0.9).sum()))
                if not j:
                    rows.append((c, None))
                    continue
                g = r.read(window=Window(col, row, 64, 64)).astype(np.float32)
                a = decode(data[j[0], :, row - y0:row - y0 + 64, col - x0:col - x0 + 64])
                ok = (g > 0).all(0) & np.isfinite(a).all(0)
                if ok.mean() < 0.9:
                    rows.append((c, "partial"))
                    continue
                gd = 10 * np.log10(np.where(g > 0, g, 1)).mean(0)
                ad = np.where(ok, a.mean(0), gd)
                ncc0 = float(np.corrcoef(ad.ravel(), gd.ravel())[0, 1])
                pk, dy, dx = offset(ad, gd)
                rows.append((c, (ncc0, dy, dx, float(np.median((ad - gd)[ok])))))
    n = len(rows)
    m = [v for _, v in rows if isinstance(v, tuple)]
    print(f"{len(files)} files, {len(bad)} unreadable, {n} chips")
    for b in bad[:5]:
        print("  unreadable:", b)
    print(f"post scene found and comparable: {len(m)} chips; no post scene in stack: "
          f"{sum(v is None for _, v in rows)}; partial coverage: {sum(v == 'partial' for _, v in rows)}")
    if m:
        a = np.array(m)
        print(f"NCC at zero offset: median {np.median(a[:, 0]):.4f}, 1st pct {np.percentile(a[:, 0], 1):.4f}, "
              f"share > .99 {np.mean(a[:, 0] > .99):.3f}")
        print(f"best offset (0, 0): {np.mean((a[:, 1] == 0) & (a[:, 2] == 0)):.3f} of chips; "
              f"dB bias median {np.median(a[:, 3]):+.4f}, |bias| 99th pct {np.percentile(np.abs(a[:, 3]), 99):.4f}")
    f_ = np.array(full)
    print(f"dates > 90% coverage per chip: median {np.median(f_):.0f}, pct 5/25 {np.percentile(f_, [5, 25])}, "
          f"chips with < 8: {np.mean(f_ < 8):.3f}")
    worst = sorted([(v[0], c) for c, v in rows if isinstance(v, tuple)])[:5]
    print("lowest NCC chips:", [(round(s, 3), c) for s, c in worst])


if __name__ == "__main__":
    main()
