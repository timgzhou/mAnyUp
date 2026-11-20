"""DailyWildfireCAN (arXiv:2611.14207) samples rebuilt from the raw per-fire h5 files.

The released packed samples (364 GB for the 3-day set) repeat every static layer per day; we
keep only the raw h5 (162 GB, data/DailyWildfireCAN/raw_data/fire_data) and rebuild each
sample on the fly, following the authors' generator (samples_generation/
data_generator_advanced_timeseries.py, github.com/hagerradi/DailyWildFireCAN @7274165),
reimplemented here (the repo has no licence file). `tests`/`verify` compares against the
released test_hard.tar.

A sample = a tile and a start day-of-burn d: input days d .. d+T-1 (every day must have fire
activity of the split's fires in that tile), target = pixels newly burned on day d+T.
Channels (50): 14 dynamic (6 ERA5 weather z-scored, evi, ndvi raw, 6 S2 bands x 1e-4, NaN -> 0),
34 static (dem, slope z; aspect sin/cos; biomass z, closure/prcb/prcc min-max, height z;
8 species min-max; CCRS 15 one-hot; HII log1p(x/100); past-fire NBAC), 2 fire state
(burned-so-far = OR of the fire's `cumuarea` over its days up to this one, merged over the
tile's fires; arrival = fireday/100 at first burn). Label = OR over the target day's fires of
`cumuarea`, minus the last input day's burned-so-far; 1-pixel holes filled (as their loader).
"""
from __future__ import annotations

import json
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from skimage import morphology

ROOT = Path("data/DailyWildfireCAN")
H5_DIR = ROOT / "raw_data" / "fire_data"
YEARS = range(2017, 2025)
SPLITS = ("train", "val", "test_easy", "test_medium", "test_hard")

DYNAMIC = ["tmax", "rh", "ws", "prec", "u10", "v10", "evi", "ndvi",
           "s2_b02", "s2_b03", "s2_b04", "s2_b08", "s2_b11", "s2_b12"]
STATIC = ["dem", "slope", "aspect", "biomass", "closure", "prcb", "prcc", "height",
          "prc_balsam_fir", "prc_black_spruce", "prc_douglas_fir", "prc_jack_pine",
          "prc_lodgepole_pine", "prc_ponderosa_pine", "prc_tamarack", "prc_white_red_pine",
          "ccrs_landcover", "hii", "annual_disturbance_nbac"]
CCRS_CLASSES = [1, 2, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
N_CHANNELS = 50
N_DYNAMIC = 14            # channels 0-13 change daily (as do the last 2, the fire state)
FIRE_FEATURE = "cumuarea"

_CCRS = np.full(256, 15, np.int64)
for _i, _c in enumerate(CCRS_CLASSES):
    _CCRS[_c] = _i


def load_mapper() -> dict:
    m = {}
    for y in YEARS:
        p = ROOT / "raw_data" / "metadata_fires_per_year" / f"tile_dob_mapper_{y}.json"
        m.update(json.load(open(p)))
    return m


def load_split_ids() -> dict[str, list[str]]:
    """train / val / test_easy from the released split file; test_medium / test_hard are not in
    it and are recovered from the released archives (recover_test_ids.py)."""
    ids = json.load(open(ROOT / "mono_temporal_samples" / "trainvaltest_splitting_IDs.json"))
    rec = ROOT / "recovered_test_ids.json"
    if rec.exists():
        ids.update(json.load(open(rec)))
    return {k: [str(v) for v in vs] for k, vs in ids.items()}


def load_stats() -> dict:
    return json.load(open(ROOT / "multi_temporal_samples" / "training_stats_multi_temporal_samples.json"))


def _date(day_group) -> str | None:
    a = day_group.attrs
    s = a.get("noon_utc") or a.get("start_utc") or a.get("end_utc")
    if s is None:
        return None
    s = s.decode() if isinstance(s, bytes) else s
    return s.split("T")[0]


def _sat_age(day_group) -> float:
    exp = _date(day_group)
    if not exp or "satellite" not in day_group or "cloud_cover_stats" not in day_group["satellite"].attrs:
        return 0.0
    try:
        st = day_group["satellite"].attrs["cloud_cover_stats"]
        st = json.loads(st.decode() if isinstance(st, bytes) else st)
        e = datetime.strptime(exp, "%Y-%m-%d")
        gaps = [(e - datetime.strptime(s["acquisition_date"], "%Y-%m-%d")).days
                for s in st if s.get("acquisition_date")]
        gaps = [g for g in gaps if g >= 0]
        return float(min(gaps)) if gaps else 0.0
    except Exception:
        return 0.0


class H5Cache:
    def __init__(self, cap=256):
        self.cap, self.h = cap, OrderedDict()

    def __call__(self, fire_id: str) -> h5py.File:
        p = H5_DIR / f"fire_{fire_id}.h5"
        if p in self.h:
            self.h.move_to_end(p)
            return self.h[p]
        if len(self.h) >= self.cap:
            self.h.popitem(last=False)[1].close()
        self.h[p] = h5py.File(p, "r")
        return self.h[p]


def build_index(mapper: dict, id_list, T: int = 3, h5=None) -> list[dict]:
    """The authors' _index_files: every mapper key (tile, year, dob) whose next T days all have
    activity of id_list fires in that tile, whose files open with 256 px days without a
    quality_mask, and whose day dob+T has activity too."""
    ids = set(map(str, id_list))
    h5 = h5 or H5Cache()
    out = []
    for key in mapper:
        tile, rest = key.split("_DOB_")
        year, dob = (int(v) for v in rest.split("_"))
        seq, ages, date, ok = [], [], [0, 0, 0], True
        for step in range(T):
            fires = [f for f in mapper.get(f"{tile}_DOB_{year}_{dob + step}", []) if str(f["fire_id"]) in ids]
            if not fires:
                ok = False
                break
            try:
                g = h5(fires[0]["fire_id"])[f"{tile}/days/{fires[0]['day_key']}"]
                first = next(iter(g["features"].keys()))
                if g[f"features/{first}"].shape != (256, 256) or "quality_mask" in g:
                    ok = False
                    break
                ages.append(_sat_age(g))
                if step == 0:
                    d = _date(g)
                    if d:
                        dt = datetime.strptime(d, "%Y-%m-%d")
                        date = [dt.year, dt.month, dt.day]
            except Exception:
                ok = False
                break
            seq.append(fires)
        if not ok:
            continue
        nxt = [f for f in mapper.get(f"{tile}_DOB_{year}_{dob + T}", []) if str(f["fire_id"]) in ids]
        if not nxt:
            continue
        out.append(dict(tile=tile, year=year, dob=dob, seq=seq, next=nxt, delta_t=ages, fire_date=date))
    return out


def _static_block(g, stats) -> np.ndarray:
    """34 static channels of one tile (as the authors normalise them)."""
    sg = g["static_features"]
    ch = []
    for f in STATIC:
        if f == "ccrs_landcover":
            idx = _CCRS[sg[f][:].astype(np.int64)]
            ch.extend((idx == k).astype(np.float32) for k in range(15))
            continue
        a = sg[f][:].astype(np.float32)
        if f == "aspect":
            r = a * (np.pi / 180.0)
            ch += [np.sin(r), np.cos(r)]
            continue
        if f == "hii":
            ch.append(np.log1p(a / 100.0))
            continue
        v = ~np.isnan(a)
        if f == "annual_disturbance_nbac":           # raw classes 1-6 + 255 nodata; release = (class 1, wildfire)
            ch.append((a == 1).astype(np.float32))
            continue
        if f.startswith("prc") or f == "closure":
            lo, hi = stats[f]["min"], stats[f]["max"]
            a[v] = (a[v] - lo) / (hi - lo) if hi > lo else 0.0
        elif f in stats:
            a[v] = (a[v] - stats[f]["mean"]) / stats[f]["std"]
        ch.append(a)
    return np.stack(ch)


def _dynamic_block(day, stats) -> np.ndarray:
    ch = []
    for f in DYNAMIC:
        if f.startswith("s2_"):
            a = day[f"satellite/{f}"][:].astype(np.float32)
            v = ~np.isnan(a)
            a = a * 1e-4
        else:
            a = day[f"features/{f}"][:].astype(np.float32)
            v = ~np.isnan(a)
            if f in stats and f not in ("ndvi", "evi"):
                a[v] = (a[v] - stats[f]["mean"]) / stats[f]["std"]
        a[~v] = 0.0
        ch.append(a)
    return np.stack(ch)


def _fire_state(h5, tile, fires, mask=None):
    """Burned-so-far + arrival grid over the step's fires (each fire's own history of days)."""
    mask = np.zeros((256, 256), bool) if mask is None else mask
    arr = np.zeros((256, 256), np.float32)
    for f in fires:
        days = h5(f["fire_id"])[f"{tile}/days"]
        keys = sorted(days.keys())
        for k in keys[:keys.index(f["day_key"]) + 1]:
            dm = days[k][f"features/{FIRE_FEATURE}"][:] > 0
            fd = days[k].attrs.get("fireday", -1)
            if fd > 0:
                arr[dm & ~mask] = float(fd) / 100.0
            mask |= dm
    return mask, arr


def load_sample(s: dict, stats: dict, h5: H5Cache, fill_holes: bool = True):
    """-> x (T, 50, 256, 256) float32, y (256, 256) uint8 (as the released samples + their loader)."""
    tile, T = s["tile"], len(s["seq"])
    x = np.zeros((T, N_CHANNELS, 256, 256), np.float32)
    for t, fires in enumerate(s["seq"]):
        f0 = h5(fires[0]["fire_id"])
        day = f0[f"{tile}/days/{fires[0]['day_key']}"]
        x[t, :N_DYNAMIC] = _dynamic_block(day, stats)
        x[t, N_DYNAMIC:N_DYNAMIC + 34] = _static_block(f0[tile], stats)
        m, a = _fire_state(h5, tile, fires)
        x[t, -2], x[t, -1] = m, a
    nxt = np.zeros((256, 256), bool)
    for f in s["next"]:
        nxt |= h5(f["fire_id"])[f"{tile}/days/{f['day_key']}/features/{FIRE_FEATURE}"][:] > 0
    y = nxt & ~(x[-1, -2] > 0)
    if fill_holes:
        y = morphology.remove_small_holes(y, area_threshold=1)
    return x, y.astype(np.uint8)
