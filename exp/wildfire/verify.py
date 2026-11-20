"""Recover a released test split's fire IDs and check our rebuilt samples against the release.

1. Match every released sample (released_index_<split>.json: tile centre, start date) to a
   mapper key (tile, year, start day-of-burn); the split's fire IDs = every fire active in those
   tiles on the sample's days (a tile's fire activity is all in one split).
2. Rebuild the split's index with those IDs (exp.wildfire.data.build_index): sample count and
   keys must equal the release.
3. Rebuild --n samples and compare x / y with the released npz (float16), channel by channel.

    python -m exp.wildfire.verify test_hard --n 40
"""
import argparse
import io
import json
import tarfile
from datetime import date

import numpy as np

from exp.wildfire import data as D


def tile_centres(mapper, years):
    h5, out = D.H5Cache(), {}
    for key, fires in mapper.items():
        tile, rest = key.split("_DOB_")
        y = int(rest.split("_")[0])
        if y not in years or (tile, y) in out:
            continue
        g = h5(fires[0]["fire_id"])[tile]["coords"]
        out[(tile, y)] = (float(g["theoretical_lon"][127, 127]), float(g["theoretical_lat"][127, 127]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    rel = json.load(open(D.ROOT / f"released_index_{a.split}.json"))
    mapper = D.load_mapper()
    years = {r["fire_date"][0] for r in rel}
    cen = tile_centres(mapper, years)
    by_c = {}
    for (tile, y), (lon, lat) in cen.items():
        by_c.setdefault((round(lon, 3), round(lat, 3), y), []).append(tile)
    fires, keyof, miss = set(), {}, 0
    for r in rel:
        y, mo, d = r["fire_date"]
        lon, lat = r["coords"]
        tiles = by_c.get((round(lon, 3), round(lat, 3), y), [])
        doy = date(y, mo, d).timetuple().tm_yday
        hit = None
        for tile in tiles:
            for dob in (doy, doy - 1, doy + 1):            # fire day vs UTC date
                if dob % 256 == r["positions"][0] and f"{tile}_DOB_{y}_{dob}" in mapper:
                    hit = (tile, y, dob)
                    break
            if hit:
                break
        if hit is None:
            miss += 1
            continue
        keyof[r["name"]] = hit
        tile, y, dob = hit
        for k in range(4):
            fires |= {str(f["fire_id"]) for f in mapper.get(f"{tile}_DOB_{y}_{dob + k}", [])}
    print(f"matched {len(keyof)}/{len(rel)} released samples ({miss} unmatched), {len(fires)} fires")
    known = D.load_split_ids()
    for s, ids in known.items():
        ov = fires & set(ids)
        if ov and s != a.split:
            print(f"  WARNING {len(ov)} of these fires are in released split {s}")
    rec_p = D.ROOT / "recovered_test_ids.json"
    rec = json.load(open(rec_p)) if rec_p.exists() else {}
    rec[a.split] = sorted(fires)
    json.dump(rec, open(rec_p, "w"))

    idx = D.build_index(mapper, sorted(fires), 3)
    ours = {(s["tile"], s["year"], s["dob"]) for s in idx}
    theirs = set(keyof.values())
    print(f"rebuilt index: {len(idx)} samples (release {len(rel)}); "
          f"ours-only {len(ours - theirs)}, release-only {len(theirs - ours)}")
    if ours - theirs:
        print("  ours-only e.g.", sorted(ours - theirs)[:5])

    # bit-level comparison on the first n samples present locally
    tar_p = D.ROOT / "multi_temporal_samples" / f"{a.split}.tar"
    if not tar_p.exists():
        return
    by_key = {(s["tile"], s["year"], s["dob"]): s for s in idx}
    stats, h5 = D.load_stats(), D.H5Cache()
    diffs, ydiff, n = np.zeros(D.N_CHANNELS), 0, 0
    worst = {}
    with tarfile.open(tar_p) as t:
        for m in t:
            if n >= a.n or not m.name.endswith(".npz") or m.name not in keyof or keyof[m.name] not in by_key:
                continue
            r = np.load(io.BytesIO(t.extractfile(m).read()))
            x, y = D.load_sample(by_key[keyof[m.name]], stats, h5, fill_holes=False)
            xr = r["x"].astype(np.float32)
            d = np.abs(x.astype(np.float16).astype(np.float32) - xr)
            d[np.isnan(d) & np.isnan(xr) & np.isnan(x)] = 0
            mx = np.nan_to_num(d, nan=np.inf).max(axis=(0, 2, 3))
            diffs = np.maximum(diffs, mx)
            for c in np.nonzero(mx > 1e-3)[0]:
                worst.setdefault(int(c), (m.name, float(mx[c]), float(np.nanmean(xr[:, c])), float(np.nanmean(x[:, c]))))
            ydiff += int((y != r["y"]).sum())
            if not np.array_equal(r["delta_t"], np.array(by_key[keyof[m.name]]["delta_t"], dtype=r["delta_t"].dtype)):
                print("  delta_t differs", m.name, r["delta_t"], by_key[keyof[m.name]]["delta_t"])
            n += 1
    print(f"compared {n} samples: label pixels differing {ydiff}; channels with max |diff| > 1e-3:")
    for c, (nm, mx, mr, mo) in sorted(worst.items()):
        print(f"  ch {c:2d} {D_NAMES[c]:>18s}: max diff {mx:.4g}  e.g. {nm}: release mean {mr:.4g}, ours {mo:.4g}")
    if not worst:
        print("  none: x matches the release to float16")


D_NAMES = (["tmax", "rh", "ws", "prec", "u10", "v10", "evi", "ndvi", "b02", "b03", "b04", "b08", "b11", "b12",
            "dem", "slope", "aspect_sin", "aspect_cos", "biomass", "closure", "prcb", "prcc", "height"]
           + [f"species{i}" for i in range(8)] + [f"ccrs{i}" for i in range(15)]
           + ["hii", "nbac", "burned", "arrival"])

if __name__ == "__main__":
    main()
