"""Per-tile shift of the RTC series onto GEOID's grid: normalised cross-correlation of the RTC
frame at GEOID's post date with GEOID's own GRD post (mean of VV, VH in dB), shifts within
+-R px, summed over the tile's chips, peak refined to sub-pixel (parabola). -> <split>.shift.json
{chip: [dy, dx, peak corr, corr at zero shift]}; the series frame aligned is R(y + dy, x + dx).

    python -m exp.geoidchange.align
"""
import json
from collections import defaultdict

import numpy as np

from exp.geoidchange.harness import NODATA, ROOT, Chips

R = 4


def db(x):
    x = np.asarray(x, np.float32)
    ok = x != NODATA
    m = np.where(ok, x / 100, np.nan).mean(0)
    return np.where(np.isfinite(m), m, np.nanmedian(m))


def surface(a, g):
    """corr[dy, dx] of g's centre with a shifted by (dy, dx)."""
    gc = g[R:-R, R:-R]
    gc = (gc - gc.mean()) / (gc.std() + 1e-6)
    out = np.zeros((2 * R + 1, 2 * R + 1))
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            ac = a[R + dy:64 - R + dy, R + dx:64 - R + dx]
            out[dy + R, dx + R] = (gc * (ac - ac.mean()) / (ac.std() + 1e-6)).mean()
    return out


def peak(s):
    i, j = np.unravel_index(s.argmax(), s.shape)
    def para(m, c, p):
        d = m - 2 * c + p
        return 0.0 if d >= 0 else 0.5 * (m - p) / d
    fy = para(s[i - 1, j], s[i, j], s[i + 1, j]) if 0 < i < 2 * R else 0.0
    fx = para(s[i, j - 1], s[i, j], s[i, j + 1]) if 0 < j < 2 * R else 0.0
    return i - R + fy, j - R + fx


if __name__ == "__main__":
    for split in ("val", "test", "train"):
        c = Chips(split)
        surf, tile_of = {}, {}
        for i, r in enumerate(c.recs):
            j = np.nonzero(r["day"] == r["post"])[0]
            if not len(j):
                continue
            a = db(c.X[r["off"] + int(j[0])])
            g = db(c.G[i][1])
            surf[i] = surface(a, g)
            tile_of[i] = r["chip"].split("@")[0]
        by_tile = defaultdict(list)
        for i, t in tile_of.items():
            by_tile[t].append(i)
        out = {}
        for t, ids in by_tile.items():
            s = sum(surf[i] for i in ids)
            dy, dx = peak(s)
            for i in ids:
                out[c.recs[i]["chip"]] = [round(float(dy), 2), round(float(dx), 2),
                                          round(float(surf[i].max()), 3), round(float(surf[i][R, R]), 3)]
        json.dump(out, open(f"{ROOT}/{split}.shift.json", "w"))
        v = np.array(list(out.values()))
        mag = np.hypot(v[:, 0], v[:, 1])
        print(f"{split}: {len(out)} chips, {len(by_tile)} tiles | |shift| px pct 10/50/90 "
              f"{np.percentile(mag, [10, 50, 90]).round(2)} | corr at 0 {np.median(v[:, 3]):.3f} -> "
              f"at peak {np.median(v[:, 2]):.3f}", flush=True)
