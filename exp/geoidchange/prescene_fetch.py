"""Planetary Computer sentinel-1-rtc copy of GEOID-Flood's CURATED PRE-EVENT scene, on the 512-px same-scene
quadrants (exp.geoidchange.tilecache) -- the 'curated pre' setting of the GEOID paper baselines (2026-11-21).

GEOID's pre = the CEMS-reported pre-event image (or the nearest acquisition before the event): median 162 d
before the post, often another orbit than the post. Per tile: find the PC pass within SCENE_TOL of GEOID's pre
time, estimate its whole-pixel offset against GEOID's own pre raster (as tileseries_fetch does on the post),
read the quadrants in dB centi-units.

    <out>/<event>/<tile>.npz   quads (Q,), data (2, Q, 512, 512) int16 (VV, VH centi-dB, -32768 nodata),
                               time (str), shift (2,), pre_ncc (2,)
    python -m exp.geoidchange.prescene_fetch [--splits train,val,test --shard i --num_shards n]
Resumable (existing / .missing files skipped).
"""
import argparse
import datetime as dt
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from exp.geoidchange.tileseries_fetch import S, quads_by_tile, shift_of, to_db
from exp.geoidflood.fetch_s1_series import ROOT, SCENE_TOL, Token, read_acquisition, scene_time, search

OUT = Path("data/GEOID-Flood-prescene-rtc")


def fetch_pre(tile, quads, token):
    pre = scene_time(tile, "pre")
    event = tile.rsplit("-", 1)[0]
    ref = sorted((ROOT / event / "s1grd").glob(f"{tile}_s1grd_pre_*.tif"))[0]
    with rasterio.open(ref) as g:
        grid = (g.crs, g.transform, g.width, g.height)
        bbox = list(transform_bounds(g.crs, "EPSG:4326", *g.bounds))
    items = search(bbox, pre - dt.timedelta(days=1), pre + dt.timedelta(days=1))
    passes = defaultdict(list)
    for it in items:
        p = it["properties"]
        passes[(p.get("platform"), p.get("sat:absolute_orbit"), p["datetime"][:10])].append(it)
    t_of = {k: dt.datetime.fromisoformat(min(i["properties"]["datetime"] for i in v).replace("Z", "+00:00"))
            .replace(tzinfo=None) for k, v in passes.items()}
    hit = [k for k in passes if abs(t_of[k] - pre) <= SCENE_TOL]
    if not hit:
        return {"error": "pre scene not on Planetary Computer"}
    pk = hit[0]
    r0, c0 = min(r for _, r, _ in quads), min(c for _, _, c in quads)
    win = Window(c0, r0, max(c for _, _, c in quads) + S - c0, max(r for _, r, _ in quads) + S - r0)
    with rasterio.open(ref) as g:
        geo = to_db(g.read(window=win, boundless=True, fill_value=0).astype(np.float32))[0].astype(np.float32)
    pc = to_db(read_acquisition(passes[pk], grid, win, token))[0].astype(np.float32)
    dy, dx, ncc0, ncc = shift_of(pc, geo)
    grid = (grid[0], grid[1] * Affine.translation(-dx, -dy), grid[2], grid[3])
    x = read_acquisition(passes[pk], grid, win, token)
    data = np.stack([to_db(x[:, r - r0:r - r0 + S, c - c0:c - c0 + S]) for _, r, c in quads], 1)
    return dict(quads=np.array([q for q, _, _ in quads], np.int32), data=data, time=np.array(t_of[pk].isoformat()),
                shift=np.array([dy, dx], np.int32), pre_ncc=np.array([ncc0, ncc], np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_hours", type=float, default=2.8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0, token = time.time(), Token()
    tiles = list(quads_by_tile(None, a.splits.split(",")).items())[a.shard::a.num_shards]
    if a.limit:
        tiles = tiles[:a.limit]
    print(f"shard {a.shard}/{a.num_shards}: {len(tiles)} tiles", flush=True)
    ok = bad = 0
    for tile, quads in tiles:
        if time.time() - t0 > a.max_hours * 3600:
            print("max_hours reached", flush=True)
            break
        p = OUT / tile.rsplit("-", 1)[0] / f"{tile}.npz"
        if p.exists() or p.with_suffix(".missing").exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            r = fetch_pre(tile, quads, token)
        except Exception as e:                                          # noqa: BLE001 -- retried by a rerun
            print(tile, "FAILED", repr(e)[:200], flush=True)
            bad += 1
            continue
        if "error" in r:
            p.with_suffix(".missing").write_text(r["error"])
            print(tile, r["error"], flush=True)
            continue
        np.savez(p, **r)
        ok += 1
        print(f"{tile}: pre {r['time']} shift {r['shift'].tolist()} ncc {r['pre_ncc'].round(3).tolist()}", flush=True)
    print(f"shard {a.shard} done: {ok} fetched, {bad} failed", flush=True)


if __name__ == "__main__":
    main()
