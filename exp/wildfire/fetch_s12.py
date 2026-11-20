"""Sentinel-2 L2A + Sentinel-1 RTC series for DailyWildfireCAN fire tiles (Planetary Computer, free),
on each tile's own EPSG:3347 grid, so labels and imagery align by construction: the 90 m label
grid's corners are multiples of 90 m, and the 10 m grid nests 9 x 9 pixels in each label pixel.

Per tile-year (a 256 x 256 px, 23 km tile in one fire season):
  * burn day map (90 m): day-of-year each pixel first burned (CFSDS via the raw h5: first day the
    pixel is in any of the tile's fires' `cumuarea`), 0 = unburned
  * crop = the burned area's bounding box + MARGIN, in whole 90 m pixels (full tile at most)
  * S2: EVERY L2A date from PRE days before the first burn to POST days after the last whose crop is
    at most MAX_NODATA no data (SCL 0 / outside the swath); cloudy and smoky dates are kept (the model
    learns to ignore them); more than CAP dates -> CAP evenly spaced ones. s2_clear = SCL clear share
    (vegetation / bare / water / unclassified / dark). 10 m bands at 10 m, 20 m bands + SCL at 20 m.
    (--pilot: the 2026-11-18 pilot's selection instead, N_S2 = 8: N_PRE clearest pre-fire + spread.)
  * S1: RTC passes of the most frequent relative orbit over the window, at most CAP evenly spaced,
    VV/VH centi-dB int16 at 10 m (as the GEOID series).

    <out>/<tile>_<year>.npz
        burn_doy  (h, w) uint16           90 m crop
        s2_10     (D, 4, 9h, 9w) uint16   B02 B03 B04 B08, 0 = no data
        s2_20     (D, 6, 4.5h, 4.5w) uint16  B05 B06 B07 B8A B11 B12 (h, w rounded up to even)
        scl       (D, 4.5h, 4.5w) uint8
        s2_time   (D,) str, s2_clear (D,) float
        s1        (A, 2, 9h, 9w) int16    VV, VH centi-dB, -32768 = no data
        s1_time   (A,) str, rel_orbit
        crop      (4,) int  row0, col0, h, w in 90 m tile pixels; e0, n0 tile corner (EPSG:3347)

    python -m exp.wildfire.fetch_s12 --shard 0 --num_shards 32      # every tile-year, eval splits first
    python -m exp.wildfire.fetch_s12 --pilot 20 --out data/DailyWildfireCAN-S12-pilot
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py  # noqa: F401  -- before rasterio: GDAL loads its own HDF5 1.14.2 and h5py (1.14.6) then fails to import
import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from exp.wildfire import data as D

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{}"
CRS3347 = CRS.from_epsg(3347)
B10, B20 = ("B02", "B03", "B04", "B08"), ("B05", "B06", "B07", "B8A", "B11", "B12")
CLEAR = (4, 5, 6, 7, 2)                 # SCL vegetation, bare, water, unclassified, dark area
PRE, POST, MARGIN = 20, 10, 11          # days before first / after last burn; crop margin (90 m px ~ 1 km)
N_S2, N_PRE = 8, 2                      # --pilot selection only
CAP, MAX_NODATA = 32, 0.5
ORDER = ("test_hard", "test_medium", "test_easy", "val", "train")
NODATA = -32768


def _json(url, body=None, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode() if body else None,
                                         {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


class Token:
    def __init__(self, collection):
        self.url, self.lock, self.v, self.t = TOKEN.format(collection), threading.Lock(), None, 0.0

    def get(self):
        with self.lock:
            if self.v is None or time.time() - self.t > 20 * 60:
                self.v, self.t = _json(self.url)["token"], time.time()
            return self.v


def search(collection, bbox, t0, t1):
    body = {"collections": [collection], "bbox": bbox, "limit": 1000,
            "datetime": f"{t0.isoformat()}T00:00:00Z/{t1.isoformat()}T23:59:59Z"}
    items, url = [], STAC
    while True:
        r = _json(url, body)
        items += r["features"]
        nxt = [l for l in r.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            return items
        url, body = nxt[0]["href"], nxt[0].get("body", body)


def read(items, asset, transform, w, h, token, resampling=Resampling.bilinear, nodata=0):
    """Mosaic (first valid) of one date's items' asset on the given EPSG:3347 grid -> float32, NaN no data."""
    out = np.full((h, w), np.nan, np.float32)
    for it in items:
        if asset not in it["assets"]:
            continue
        href = it["assets"][asset]["href"] + "?" + token.get()
        for a in range(4):
            try:
                with rasterio.open(href) as src, WarpedVRT(src, crs=CRS3347, transform=transform, width=w, height=h,
                                                           resampling=resampling, src_nodata=src.nodata if src.nodata is not None else nodata,
                                                           nodata=np.nan, dtype="float32") as v:
                    x = v.read(1)
                break
            except Exception as e:
                if "404" in str(e):              # asset missing on Planetary Computer: skip this item
                    x = None
                    break
                if a == 3:
                    raise
                time.sleep(2 ** a)
        if x is None:
            continue
        fill = np.isnan(out) & np.isfinite(x)
        out[fill] = x[fill]
        if not np.isnan(out).any():
            break
    return out


def burn_doy(tile, year, fire_ids, h5) -> np.ndarray:
    doy = np.zeros((256, 256), np.uint16)
    for fid in fire_ids:
        days = h5(fid)[f"{tile}/days"]
        for k in sorted(days, key=lambda k: days[k].attrs["DOB"]):
            m = (days[k][f"features/{D.FIRE_FEATURE}"][:] > 0) & (doy == 0)
            doy[m] = int(days[k].attrs["DOB"])
    return doy


def tile_years(mapper):
    ty = defaultdict(set)
    for key, fires in mapper.items():
        tile, rest = key.split("_DOB_")
        ty[(tile, int(rest.split("_")[0]))] |= {str(f["fire_id"]) for f in fires}
    return ty


def spread_pick(cands, k, t0, t1):
    """k candidates (date, clear) spread over [t0, t1]: the clearest in each of k equal time bins,
    then fill with the clearest remaining."""
    if len(cands) <= k:
        return sorted(cands)
    span = max((t1 - t0).days, 1)
    bins = defaultdict(list)
    for c in cands:
        bins[min(int((c[0] - t0).days * k / span), k - 1)].append(c)
    pick = [max(v, key=lambda c: c[1]) for v in bins.values()]
    rest = sorted(set(cands) - set(pick), key=lambda c: -c[1])
    return sorted(pick + rest[:k - len(pick)])


def evenly(seq, k):
    if len(seq) <= k:
        return list(seq)
    return [seq[i] for i in sorted(set(np.linspace(0, len(seq) - 1, k).round().astype(int)))]


def fetch(tile, year, fire_ids, h5, tok2, tok1, threads=8, pilot=False) -> dict:
    g = h5(next(iter(fire_ids)))[f"{tile}/coords"]
    e0, n0 = int(g["theoretical_easting"][0, 0]), int(g["theoretical_northing"][0, 0])
    doy = burn_doy(tile, year, fire_ids, h5)
    ys, xs = np.nonzero(doy)
    r0, r1 = max(ys.min() - MARGIN, 0), min(ys.max() + MARGIN + 1, 256)
    c0, c1 = max(xs.min() - MARGIN, 0), min(xs.max() + MARGIN + 1, 256)
    h, w = r1 - r0, c1 - c0
    h += h % 2; w += w % 2                                   # even, so the 20 m grid nests
    if r0 + h > 256: r0 = 256 - h
    if c0 + w > 256: c0 = 256 - w
    ex, ny = e0 + 90 * c0, n0 - 90 * r0                     # crop corner
    t10 = Affine(10, 0, ex, 0, -10, ny); t20 = Affine(20, 0, ex, 0, -20, ny)
    W10, H10, W20, H20 = 9 * w, 9 * h, 9 * w // 2, 9 * h // 2
    bbox = list(transform_bounds(CRS3347, "EPSG:4326", ex, ny - 90 * h, ex + 90 * w, ny))
    d_first = dt.date(year, 1, 1) + dt.timedelta(int(doy[doy > 0].min()) - 1)
    d_last = dt.date(year, 1, 1) + dt.timedelta(int(doy.max()) - 1)
    t0, t1 = d_first - dt.timedelta(PRE), d_last + dt.timedelta(POST)

    # --- S2: clear share per date from SCL, pick N_S2 dates
    by_date = defaultdict(list)
    for it in search("sentinel-2-l2a", bbox, t0, t1):
        by_date[dt.date.fromisoformat(it["properties"]["datetime"][:10])].append(it)
    def clear_of(d):
        scl = read(by_date[d], "SCL", t20, W20, H20, tok2, Resampling.nearest)
        return d, float(np.isin(scl, CLEAR).mean()), scl, float((~np.isfinite(scl) | (scl == 0)).mean())
    with ThreadPoolExecutor(threads) as ex_:
        cl = list(ex_.map(clear_of, sorted(by_date)))
    scl_of = {d: s for d, _, s, _ in cl}
    if pilot:
        cands = [(d, c) for d, c, _, _ in cl if c > 0.05]
        pre = sorted([c for c in cands if c[0] < d_first], key=lambda c: -c[1])[:N_PRE]
        during = spread_pick([c for c in cands if c[0] >= d_first], N_S2 - len(pre), d_first, t1)
        pick = sorted(pre + during)
    else:
        pick = evenly([(d, c) for d, c, _, nd in cl if nd <= MAX_NODATA], CAP)
    def s2_of(d):
        b10 = np.stack([read(by_date[d], b, t10, W10, H10, tok2) for b in B10])
        b20 = np.stack([read(by_date[d], b, t20, W20, H20, tok2) for b in B20])
        return np.nan_to_num(b10).astype(np.uint16), np.nan_to_num(b20).astype(np.uint16)
    with ThreadPoolExecutor(threads) as ex_:
        s2 = list(ex_.map(s2_of, [d for d, _ in pick]))

    # --- S1: most frequent relative orbit, up to N_S1 passes spread over the window
    passes = defaultdict(list)
    for it in search("sentinel-1-rtc", bbox, t0, t1):
        p = it["properties"]
        passes[(p.get("sat:relative_orbit"), p.get("sat:absolute_orbit"), p["datetime"][:10])].append(it)
    rel = Counter(k[0] for k in passes).most_common(1)[0][0] if passes else None
    keys = sorted((k for k in passes if k[0] == rel), key=lambda k: k[2])
    keys = evenly(keys, N_S2 if pilot else CAP)
    def s1_of(k):
        x = np.stack([read(passes[k], b, t10, W10, H10, tok1, nodata=0) for b in ("vv", "vh")])
        db = np.where(np.isfinite(x) & (x > 0), 100 * 10 * np.log10(np.clip(x, 1e-10, None)), NODATA)
        return np.clip(db, -32767, 32767).astype(np.int16)
    with ThreadPoolExecutor(threads) as ex_:
        s1 = list(ex_.map(s1_of, keys))

    return dict(burn_doy=doy[r0:r0 + h, c0:c0 + w],
                s2_10=np.stack([a for a, _ in s2]) if s2 else np.zeros((0, 4, H10, W10), np.uint16),
                s2_20=np.stack([b for _, b in s2]) if s2 else np.zeros((0, 6, H20, W20), np.uint16),
                scl=np.stack([np.nan_to_num(scl_of[d]).astype(np.uint8) for d, _ in pick]) if pick
                else np.zeros((0, H20, W20), np.uint8),
                s2_time=np.array([d.isoformat() for d, _ in pick]), s2_clear=np.array([c for _, c in pick], np.float32),
                s2_candidates=np.array([f"{d.isoformat()}:{c:.2f}:{nd:.2f}" for d, c, _, nd in cl]),
                s1=np.stack(s1) if s1 else np.zeros((0, 2, H10, W10), np.int16),
                s1_time=np.array([k[2] for k in keys]), rel_orbit=np.array(rel if rel is not None else -1),
                crop=np.array([r0, c0, h, w]), corner=np.array([e0, n0]),
                burn_span=np.array([d_first.isoformat(), d_last.isoformat()]))


def todo_all():
    """Every tile-year with a sample in any split (index_T3_<split>.json), evaluation splits first."""
    seen, out = set(), []
    for split in ORDER:
        for smp in json.load(open(D.ROOT / f"index_T3_{split}.json")):
            k = (smp["tile"], smp["year"])
            if k not in seen:
                seen.add(k); out.append((k, split))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--out", default="data/DailyWildfireCAN-S12")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_hours", type=float, default=2.7)
    ap.add_argument("--only", nargs="*", default=None, help="tile_year names to (re)fetch")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mapper, ids = D.load_mapper(), D.load_split_ids()
    split_of = {f: s for s, l in ids.items() for f in l}
    ty = tile_years(mapper)
    if a.pilot:
        by_split = defaultdict(list)
        for k, fires in sorted(ty.items()):
            s = {split_of.get(f) for f in fires} - {None}
            if len(s) == 1:
                by_split[s.pop()].append(k)
        rng = random.Random(0)
        todo = (rng.sample(by_split["train"], a.pilot // 2) + rng.sample(by_split["test_hard"], a.pilot // 4)
                + rng.sample(by_split["test_easy"], a.pilot - a.pilot // 2 - a.pilot // 4))
        todo = [(k, "pilot") for k in todo]
    else:
        todo = todo_all()
        todo = [t for t in todo if f"{t[0][0]}_{t[0][1]}" in set(a.only)] if a.only else todo[a.shard::a.num_shards]
        print(f"shard {a.shard}/{a.num_shards}: {len(todo)} tile-years", flush=True)
    h5, tok2, tok1 = D.H5Cache(), Token("sentinel-2-l2a"), Token("sentinel-1-rtc")
    t_start, n = time.time(), 0
    for (tile, year), split in todo:
        p = out / f"{tile}_{year}.npz"
        if p.exists():
            continue
        if (time.time() - t_start) / 3600 > a.max_hours:
            print("time budget: stopping for the next link", flush=True)
            return
        t = time.time()
        try:
            r = fetch(tile, year, ty[(tile, year)], h5, tok2, tok1, a.threads, pilot=bool(a.pilot))
        except Exception as e:
            print(f"{tile}_{year} FAILED {type(e).__name__}: {e}", flush=True)
            continue
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, **r)
        tmp.replace(p)
        n += 1
        print(f"{tile}_{year} {split} crop {r['crop'][2]}x{r['crop'][3]} burn {r['burn_span'][0]}..{r['burn_span'][1]} "
              f"S2 {len(r['s2_time'])}/{len(r['s2_candidates'])} S1 {len(r['s1_time'])} | {p.stat().st_size / 1e6:.0f} MB "
              f"{time.time() - t:.0f} s", flush=True)
    print(f"shard done: {n} written", flush=True)


if __name__ == "__main__":
    main()
