"""Sentinel-1 GRD from the Copernicus Data Space Ecosystem (Sentinel Hub Process API), on
GEOID-Flood's own tile grids. Credentials: ~/.config/cdse.json {client_id, client_secret}.

    python -m exp.geoidflood.cdse_grd fetch --splits val test [--max_pu 12000 --max_requests 20000]
        For the chips in data/GEOID-Flood-series-grd/chips_<split>.json: per tile, nearby chips
        share one request; dates = the acquisition closest to mid-month in each month of the
        tile's RTC series year + the 2 before GEOID's post, post and the one after; GAMMA0_ELLIPSOID
        orthorectified, default DEM, bilinear (= GEOID's own s1grd, see calibrate). ->
        data/GEOID-Flood-series-grd/<event>/<tile>_g<k>.npz (resumable; ledger.jsonl counts
        requests and processing units; stops at the caps).
    python -m exp.geoidflood.cdse_grd calibrate [--n 12]
        Re-fetch GEOID's own post scenes (a 256 x 256 px window per tile) with candidate
        processing settings and compare with GEOID's raster: integer offset of best NCC, NCC at
        zero offset, median dB bias. The setting matching at offset 0 with NCC ~ 1 is GEOID's.
"""
import argparse
import datetime as dt
import io
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from manyup.data.datasets.geoidflood import DEFAULT_ROOT, ChipSelection

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
EVAL = """//VERSION=3
function setup() { return {input: [{bands: ["VV", "VH", "dataMask"]}],
  output: {bands: 3, sampleType: "FLOAT32"}}; }
function evaluatePixel(s) { return [s.VV, s.VH, s.dataMask]; }"""
SETTINGS = {
    "gamma0_ell_cop30_bilinear": {"backCoeff": "GAMMA0_ELLIPSOID", "orthorectify": True,
                                  "demInstance": "COPERNICUS_30", "upsampling": "BILINEAR",
                                  "downsampling": "BILINEAR"},
    "gamma0_ell_default_dem_bilinear": {"backCoeff": "GAMMA0_ELLIPSOID", "orthorectify": True,
                                        "upsampling": "BILINEAR", "downsampling": "BILINEAR"},
    "gamma0_ell_cop90_bilinear": {"backCoeff": "GAMMA0_ELLIPSOID", "orthorectify": True,
                                  "demInstance": "COPERNICUS_90", "upsampling": "BILINEAR",
                                  "downsampling": "BILINEAR"},
    "gamma0_ell_cop30_bicubic": {"backCoeff": "GAMMA0_ELLIPSOID", "orthorectify": True,
                                 "demInstance": "COPERNICUS_30", "upsampling": "BICUBIC",
                                 "downsampling": "BICUBIC"},
}


class Client:
    def __init__(self):
        c = json.load(open(os.path.expanduser("~/.config/cdse.json")))
        self.cid, self.secret, self.tok, self.exp = c["client_id"], c["client_secret"], None, 0
        self.pu = 0.0

    def token(self):
        if time.time() > self.exp - 60:
            data = urllib.parse.urlencode({"grant_type": "client_credentials",
                                           "client_id": self.cid,
                                           "client_secret": self.secret}).encode()
            r = json.load(urllib.request.urlopen(urllib.request.Request(TOKEN_URL, data=data),
                                                 timeout=30))
            self.tok, self.exp = r["access_token"], time.time() + r["expires_in"]
        return self.tok

    def raw(self, body):
        """-> (tar bytes, processing units), retrying on 429 / 5xx."""
        for attempt in range(7):
            req = urllib.request.Request(PROCESS_URL, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {self.token()}", "Content-Type": "application/json",
                "Accept": "application/tar"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    return r.read(), float(r.headers.get("x-processingunits-spent", 0) or 0)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt * 2)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]}")
        raise RuntimeError("retries exhausted")

    def process(self, body):
        """-> (bands, H, W) float32 or None (no data), retrying on 429 / 5xx."""
        for attempt in range(6):
            req = urllib.request.Request(PROCESS_URL, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {self.token()}", "Content-Type": "application/json",
                "Accept": "image/tiff"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    self.pu += float(r.headers.get("x-processingunits-spent", 0) or 0)
                    with rasterio.open(io.BytesIO(r.read())) as src:
                        return src.read()
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt * 2)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:400]}")
        raise RuntimeError("retries exhausted")


def request(bounds, epsg, size, t, settings):
    t0 = (t - dt.timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (t + dt.timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"input": {"bounds": {"bbox": list(bounds),
                                 "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
                      "data": [{"type": "sentinel-1-grd",
                                "dataFilter": {"timeRange": {"from": t0, "to": t1},
                                               "acquisitionMode": "IW", "polarization": "DV",
                                               "resolution": "HIGH"},
                                "processing": settings}]},
            "output": {"width": size, "height": size,
                       "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
            "evalscript": EVAL}


def scene_time(path):
    m = re.search(r"(\d{8})T(\d{6})", Path(path).name)
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def ncc_offset(a, g, R=4):
    gc = g[R:-R, R:-R]
    gc = (gc - gc.mean()) / (gc.std() + 1e-6)
    best, at0 = (-2, 0, 0), None
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            ac = a[R + dy:a.shape[0] - R + dy, R + dx:a.shape[1] - R + dx]
            v = float((gc * (ac - ac.mean()) / (ac.std() + 1e-6)).mean())
            if (dy, dx) == (0, 0):
                at0 = v
            if v > best[0]:
                best = (v, dy, dx)
    return best, at0


def calibrate(n):
    root = Path(DEFAULT_ROOT)
    idx = json.loads((root / f"chip_index_{ChipSelection(64).key}.json").read_text())
    tiles = sorted(idx["tiles"])
    random.Random(0).shuffle(tiles)
    cl = Client()
    S = 256
    res = {k: [] for k in SETTINGS}
    done = 0
    for t in tiles:
        f = idx["tiles"][t]["post"]
        if not Path(f).exists():
            continue
        with rasterio.open(f) as r:
            w = Window((r.width - S) // 2, (r.height - S) // 2, S, S)
            g = r.read(window=w).astype(np.float32)
            bounds = rasterio.windows.bounds(w, r.transform)
            epsg = r.crs.to_epsg()
        if not (g > 0).all():
            continue
        gdb = 10 * np.log10(g)
        when = scene_time(f)
        for name, st in SETTINGS.items():
            try:
                a = cl.process(request(bounds, epsg, S, when, st))
            except RuntimeError as e:
                print(t, name, e, flush=True)
                continue
            if a is None or a[2].min() == 0 or (a[:2] <= 0).any():
                print(t, name, "partial / no data", flush=True)
                continue
            adb = 10 * np.log10(a[:2])
            (peak, dy, dx), at0 = ncc_offset(adb.mean(0), gdb.mean(0))
            bias = float(np.median(adb - gdb))
            exact = float(np.mean(np.abs(adb - gdb) < 0.01))
            res[name].append((dy, dx, at0, peak, bias, exact))
        done += 1
        print(f"{done} tiles, PU so far {cl.pu:.1f}", flush=True)
        if done >= n:
            break
    for name, v in res.items():
        if not v:
            print(f"{name:28s} no results")
            continue
        v = np.array(v)
        print(f"{name:28s} n={len(v)} offset 0: {np.mean((v[:, 0] == 0) & (v[:, 1] == 0)):.2f} "
              f"| NCC at 0 {np.median(v[:, 2]):.3f} peak {np.median(v[:, 3]):.3f} "
              f"| dB bias {np.median(v[:, 4]):+.3f} | |diff|<0.01 dB {np.median(v[:, 5]):.3f}")
    print(f"processing units spent: {cl.pu:.1f}")


OUT = Path(__file__).resolve().parents[2] / "data" / "GEOID-Flood-series-grd"
MATCH = SETTINGS_GEOID = {"backCoeff": "GAMMA0_ELLIPSOID", "orthorectify": True,
                          "upsampling": "BILINEAR", "downsampling": "BILINEAR"}
STACK = """//VERSION=3
var SEL = %s.map(function (s) { return new Date(s).getTime(); });
// TILE mosaicking: every acquisition (product frame) is its own scene, kept only if it is one
// of the picked times (+-10 min); frames of one pass are merged after the download
function setup() { return {input: [{bands: ["VV", "VH", "dataMask"]}],
  output: {bands: 1, sampleType: "UINT16"}, mosaicking: "TILE"}; }
function near(t) { var x = new Date(t).getTime(); return SEL.some(function (s) { return Math.abs(s - x) < 600000; }); }
function preProcessScenes(c) { c.scenes.tiles = c.scenes.tiles.filter(function (t) { return near(t.date); }); return c; }
function updateOutput(outputs, c) { outputs.default.bands = Math.max(2, 2 * c.scenes.length); }
function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
  outputMetadata.userData = {scenes: scenes.tiles.map(function (t) { return [t.date]; })}; }
function enc(v) { return v > 0 ? Math.max(1, Math.min(65535, Math.round((10 * Math.log(v) / Math.LN10 + 50) * 900))) : 0; }
function evaluatePixel(s) { var o = []; for (var i = 0; i < s.length; i++) { var ok = s[i].dataMask > 0;
  o.push(ok ? enc(s[i].VV) : 0, ok ? enc(s[i].VH) : 0); } if (!o.length) o = [0, 0]; return o; }"""


def decode(u):
    """uint16 -> dB (NaN where no data)."""
    return np.where(u > 0, u.astype(np.float32) / 900 - 50, np.nan)


def pick_dates(times, days, post):
    """Mid-month acquisition of every month + the 2 before post, post and the one after."""
    pi = int(np.argmin(np.abs(days - post)))
    keep = set(range(max(0, pi - 2), min(len(days), pi + 2)))
    best = {}
    for i, t in enumerate(times):
        k = (t.year, t.month)
        if k not in best or abs(t.day - 15) < best[k][0]:
            best[k] = (abs(t.day - 15), i)
    return sorted(keep | {i for _, i in best.values()})


def groups(chips):
    """Nearby chips of one tile share a request: greedy, union box <= 2 x the chips' area and
    <= 256 px a side."""
    out = []
    for c in sorted(chips):
        for g in out:
            ys = [p[0] for p in g + [c]]
            xs = [p[1] for p in g + [c]]
            h, w = max(ys) + 64 - min(ys), max(xs) + 64 - min(xs)
            if h * w <= 2 * 64 * 64 * (len(g) + 1) and max(h, w) <= 256:
                g.append(c)
                break
        else:
            out.append([c])
    return out


def merge_frames(data, scenes):
    """Frames of one pass (start times < 3 min apart) -> one scene, first valid pixel wins;
    sorted by time, newest first (as Sentinel Hub orders them)."""
    if not len(scenes):
        return data, scenes
    t = [dt.datetime.fromisoformat(str(s).replace("Z", "")) for s in scenes]
    order = sorted(range(len(t)), key=lambda i: t[i], reverse=True)
    out, names, last = [], [], None
    for i in order:
        if last is not None and abs((t[last] - t[i]).total_seconds()) < 180:
            m = out[-1][0] == 0
            out[-1][:, m] = data[i][:, m]
            continue
        out.append(data[i].copy())
        names.append(scenes[i])
        last = i
    return np.stack(out), names


def fetch_group(cl, tile, files, g, k, times, pick):
    from manyup.data.datasets.geoidflood_series import PACKED  # noqa: F401
    import tarfile
    ev = tile.rsplit("-", 1)[0]
    path = OUT / ev / f"{tile}_g{k}.npz"
    if path.exists():
        return None
    y0, x0 = min(p[0] for p in g), min(p[1] for p in g)
    h, w = max(p[0] for p in g) + 64 - y0, max(p[1] for p in g) + 64 - x0
    with rasterio.open(files["post"]) as r:
        b = rasterio.windows.bounds(Window(x0, y0, w, h), r.transform)
        epsg = r.crs.to_epsg()
        geoid_post = r.read(window=Window(x0, y0, w, h)).astype(np.float32)
    sel = [times[i].strftime("%Y-%m-%dT%H:%M:%S") + "Z" for i in pick]
    t0 = (times[pick[0]] - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (times[pick[-1]] + dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = request(b, epsg, 0, times[pick[0]], MATCH)
    body["input"]["data"][0]["dataFilter"]["timeRange"] = {"from": t0, "to": t1}
    body["output"] = {"width": w, "height": h, "responses": [
        {"identifier": "default", "format": {"type": "image/tiff"}},
        {"identifier": "userdata", "format": {"type": "application/json"}}]}
    body["evalscript"] = STACK % json.dumps(sel)
    raw, pu = cl.raw(body)
    tf = tarfile.open(fileobj=io.BytesIO(raw))
    ud = json.load(tf.extractfile("userdata.json"))
    with rasterio.open(io.BytesIO(tf.extractfile("default.tif").read())) as src:
        a = src.read()
    scenes = [s[0] if s else "" for s in ud.get("scenes", [])]
    n = len(scenes)
    data = a[:2 * n].reshape(n, 2, h, w) if n else np.zeros((0, 2, h, w), np.uint16)
    data, scenes = merge_frames(data, scenes)
    n = len(scenes)
    valid = (data[:, 0] > 0).mean((1, 2)) if n else np.zeros(0)
    # check against GEOID's own post (same processing): NCC + bias at the post date
    chk = {}
    gp = geoid_post
    for j, s in enumerate(scenes):
        if s and abs(dt.datetime.fromisoformat(s.replace("Z", "")) - files["post_time"]).total_seconds() < 600 \
                and valid[j] > 0.99 and (gp > 0).all():
            v = decode(data[j]).mean(0)
            gd = (10 * np.log10(gp)).mean(0)
            chk = {"post_ncc": float(np.corrcoef(v.ravel(), gd.ravel())[0, 1]),
                   "post_bias_db": float(np.median(v - gd))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")       # (atomic: a killed job leaves no npz)
    np.savez(tmp, data=data, scenes=np.array(scenes), valid=valid,
             chips=np.array([f"{tile}@r{p[0]}c{p[1]}" for p in g]), y0=y0, x0=x0)
    tmp.replace(path)
    return {"tile": tile, "k": k, "n_chips": len(g), "picked": len(pick), "scenes": n,
            "full": int((valid > 0.9).sum()), "pu": pu, **chk}


def fetch(splits, max_pu, max_requests, workers, limit=0):
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from manyup.data.datasets.geoidflood_series import PACKED, _meta
    root = Path(DEFAULT_ROOT)
    idx = json.loads((root / f"chip_index_{ChipSelection(64).key}.json").read_text())
    ledger = OUT / "ledger.jsonl"
    spent_pu = spent_req = 0
    if ledger.exists():
        for l in open(ledger):
            d = json.loads(l)
            spent_pu += d.get("pu", 0)
            spent_req += 1
    jobs = []
    for split in splits:
        by = defaultdict(list)
        for c in json.load(open(OUT / f"chips_{split}.json")):
            t, rc = c.split("@r")
            by[t].append(tuple(map(int, rc.split("c"))))
        for t, cs in sorted(by.items()):
            for k, g in enumerate(groups(cs)):
                jobs.append((t, k, g))
    if limit:
        jobs = jobs[:limit]
    print(f"{len(jobs)} requests planned; ledger so far {spent_req} requests, {spent_pu:.1f} PU",
          flush=True)
    cl = Client()

    def run(job):
        t, k, g = job
        p = PACKED / t.rsplit("-", 1)[0] / f"{t}.npy"
        m = _meta(str(p.with_name(p.stem + "_meta.npz")))
        times = [dt.datetime.fromisoformat(str(x)[:19]) for x in m["time"]]
        files = dict(idx["tiles"][t])
        files["post_time"] = scene_time(files["post"])
        pick = pick_dates(times, np.array(m["day"]), int(m["post_day"]))
        return fetch_group(cl, t, files, g, k, times, pick)

    done = 0
    with open(ledger, "a") as lg, ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(jobs), 64):
            if spent_pu >= max_pu or spent_req >= max_requests:
                print(f"STOP at the cap: {spent_req} requests, {spent_pu:.1f} PU", flush=True)
                return
            for res in ex.map(lambda j: _safe(run, j), jobs[i:i + 64]):
                if res is None:
                    continue
                if "error" not in res:
                    spent_pu += res["pu"]
                spent_req += 1
                lg.write(json.dumps(res) + "\n")
                done += 1
            lg.flush()
            print(f"{min(i + 64, len(jobs))}/{len(jobs)} | this run {done} requests | total "
                  f"{spent_req} requests {spent_pu:.1f} PU", flush=True)


def _safe(f, j):
    try:
        return f(j)
    except Exception as e:  # noqa: BLE001  (logged, the group is retried on the next run)
        return {"tile": j[0], "k": j[1], "error": str(e)[:300], "pu": 0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "fetch"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--max_pu", type=float, default=12000)
    ap.add_argument("--max_requests", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate(a.n)
    else:
        fetch(a.splits, a.max_pu, a.max_requests, a.workers, a.limit)
