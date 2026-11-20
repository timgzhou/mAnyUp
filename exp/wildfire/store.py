"""Compact sample store for DailyWildfireCAN, built once from the raw h5 (exp.wildfire.data).

Reading a sample from the raw h5 costs ~350 ms (14 daily + 19 static arrays per input day, and
the fire state re-reads every earlier day of every fire). The store keeps, per tile-day used by
any split, one compressed npz (14 daily channels fp16, burned-so-far + that day's raw fire mask
bit-packed, arrival fp16), and per (tile, fire file) the 34 static channels fp16; the fire state
is accumulated once per fire. Samples rebuilt from the store equal exp.wildfire.data.load_sample
(checked by `--check`).

    python -m exp.wildfire.store --build --workers 32     # CPU job
    python -m exp.wildfire.store --check 200
"""
import argparse
import json
import os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from skimage import morphology

from exp.wildfire import data as D

STORE = Path(os.environ.get("WILDFIRE_STORE", "/scratch/timz/mAnyUp/cache/wildfire_store"))


def _day_path(tile, year, dob):
    return STORE / "days" / f"{tile}_{year}_{dob}.npz"


def _static_path(tile, fire):
    return STORE / "static" / f"{tile}_{fire}.npz"


def tile_day_jobs(T=3):
    """(tile, year) -> {dob: fire list} for every input or target day of every split's samples."""
    jobs = defaultdict(dict)
    for split in D.SPLITS:
        for s in json.load(open(D.ROOT / f"index_T{T}_{split}.json")):
            for k, fires in enumerate(s["seq"] + [s["next"]]):
                jobs[(s["tile"], s["year"])][s["dob"] + k] = fires
    return jobs


def _build_group(arg):
    (tile, year), days = arg
    stats, h5 = D.load_stats(), D.H5Cache(cap=64)
    fire_cum = {}                       # fire -> {day_key: (own mask so far, own arrival so far)}
    def history(fid):
        if fid not in fire_cum:
            g = h5(fid)[f"{tile}/days"]
            m, a, out = np.zeros((256, 256), bool), np.zeros((256, 256), np.float32), {}
            for k in sorted(g.keys()):
                dm = g[k][f"features/{D.FIRE_FEATURE}"][:] > 0
                fd = g[k].attrs.get("fireday", -1)
                new = dm & ~m
                if fd > 0:
                    a[new] = float(fd) / 100.0
                m |= dm
                out[k] = (m.copy(), a.copy(), new)   # `new` = first covered on this day (arrival may stay 0)
            fire_cum[fid] = out
        return fire_cum[fid]
    n = 0
    for dob, fires in days.items():
        p = _day_path(tile, year, dob)
        if p.exists():
            continue
        f0 = h5(fires[0]["fire_id"])
        day = f0[f"{tile}/days/{fires[0]['day_key']}"]
        sp = _static_path(tile, fires[0]["fire_id"])
        if not sp.exists():
            np.savez_compressed(sp, x=D._static_block(f0[tile], stats).astype(np.float16))
        mask, arr = np.zeros((256, 256), bool), np.zeros((256, 256), np.float32)
        raw = np.zeros((256, 256), bool)
        for f in fires:                                   # the authors' cross-fire overlay order
            fm, fa, _ = history(f["fire_id"])[f["day_key"]]
            take = fm & ~mask
            arr[take] = fa[take]
            mask |= fm
            raw |= h5(f["fire_id"])[f"{tile}/days/{f['day_key']}/features/{D.FIRE_FEATURE}"][:] > 0
        try:
            dyn = D._dynamic_block(day, stats).astype(np.float16)
        except KeyError:                                  # target-only day without S2: not an input
            dyn = np.zeros((0, 256, 256), np.float16)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, dyn=dyn, burned=np.packbits(mask), raw=np.packbits(raw),
                            arrival=arr.astype(np.float16), static=fires[0]["fire_id"])
        os.replace(tmp, p)
        n += 1
    return n


def build(workers, T=3):
    (STORE / "days").mkdir(parents=True, exist_ok=True)
    (STORE / "static").mkdir(parents=True, exist_ok=True)
    jobs = sorted(tile_day_jobs(T).items(), key=lambda kv: -len(kv[1]))
    print(len(jobs), "tile-years,", sum(len(d) for _, d in jobs), "tile-days", flush=True)
    done = 0
    with Pool(workers) as pool:
        for i, n in enumerate(pool.imap_unordered(_build_group, jobs, chunksize=1)):
            done += n
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} tile-years, {done} days written", flush=True)
    print("built", done, "days", flush=True)


def load(s: dict, fill_holes: bool = True):
    """Sample from the store -> x (T, 50, 256, 256) float16, y (256, 256) uint8."""
    T = len(s["seq"])
    x = np.zeros((T, D.N_CHANNELS, 256, 256), np.float16)
    statics = {}
    for t in range(T):
        d = np.load(_day_path(s["tile"], s["year"], s["dob"] + t))
        fid = str(d["static"])
        if fid not in statics:
            statics[fid] = np.load(_static_path(s["tile"], fid))["x"]
        x[t, :D.N_DYNAMIC] = d["dyn"]
        x[t, D.N_DYNAMIC:D.N_DYNAMIC + 34] = statics[fid]
        x[t, -2] = np.unpackbits(d["burned"]).reshape(256, 256)
        x[t, -1] = d["arrival"]
    nxt = np.unpackbits(np.load(_day_path(s["tile"], s["year"], s["dob"] + T))["raw"]).reshape(256, 256) > 0
    y = nxt & ~(x[-1, -2] > 0)
    if fill_holes:
        y = morphology.remove_small_holes(y, area_threshold=1)
    return x, y.astype(np.uint8)


def check(n, T=3):
    import random
    rng = random.Random(0)
    stats, h5, bad = D.load_stats(), D.H5Cache(), 0
    for split in D.SPLITS:
        idx = json.load(open(D.ROOT / f"index_T{T}_{split}.json"))
        for s in rng.sample(idx, min(n // len(D.SPLITS), len(idx))):
            xs, ys = load(s)
            xr, yr = D.load_sample(s, stats, h5)
            if not (np.array_equal(xs, xr.astype(np.float16), equal_nan=True) and np.array_equal(ys, yr)):
                bad += 1
                c = np.nonzero(np.abs(xs.astype(np.float32) - xr.astype(np.float16).astype(np.float32)).max(axis=(0, 2, 3)) > 0)[0]
                print("MISMATCH", split, s["tile"], s["year"], s["dob"], "channels", c.tolist(), "y", int((ys != yr).sum()))
    print("store check:", "all equal" if bad == 0 else f"{bad} mismatches")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    if a.build:
        build(a.workers)
    if a.check:
        check(a.check)
