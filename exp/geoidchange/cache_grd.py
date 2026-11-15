"""The harness cache (exp.geoidchange.cache layout) from the fetched GRD stacks
(exp.geoidflood.cdse_grd fetch): every chip of chips_<split>.json that has a stack, its dates
(GEOID's own processing and grid), label, and GEOID's pre / post.

    python -m exp.geoidchange.cache_grd       # -> data/GEOID-Flood-series-grd/cache/
"""
import csv
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from exp.geoidflood.cdse_grd import OUT, decode
from manyup.data.datasets.geoidflood import DEFAULT_ROOT, ChipSelection, to_db

ROOT = Path(DEFAULT_ROOT)
CACHE = OUT / "cache"
_DATE = re.compile(r"(\d{8})")


def days(s):
    return (dt.datetime.strptime(s, "%Y%m%d").date() - dt.date(1970, 1, 1)).days


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    ev = {}
    with open(ROOT / "data_tiles_s256_st128.csv") as f:
        for r in csv.DictReader(f):
            ev[r["label_id"][:-len("_label")]] = (dt.date.fromisoformat(r["event_date"][:10])
                                                  - dt.date(1970, 1, 1)).days
    idx = json.loads((ROOT / f"chip_index_{ChipSelection(64).key}.json").read_text())
    where = {}
    for f in sorted(OUT.glob("EMSR*/*.npz")):
        if f.name.endswith(".part.npz"):
            continue
        for c in np.load(f)["chips"]:
            where[str(c)] = f
    for split in ("val", "test", "train"):
        chips = [c for c in json.load(open(OUT / f"chips_{split}.json")) if c in where]
        recs, ys, gs, off = [], [], [], 0
        with open(CACHE / f"{split}.x", "wb") as fx:
            for c in chips:
                z = np.load(where[c])
                tile, rc = c.split("@r")
                row, col = map(int, rc.split("c"))
                y0, x0 = int(z["y0"]), int(z["x0"])
                a = z["data"][:, :, row - y0:row - y0 + 64, col - x0:col - x0 + 64]
                t = [dt.datetime.fromisoformat(str(s).replace("Z", "")) for s in z["scenes"]]
                files = idx["tiles"][tile]
                # the post day keeps GEOID's own pass only (two passes on a day are both in the
                # stack; the harness finds the post date by day)
                pt = dt.datetime.strptime(re.search(r"(\d{8}T\d{6})", Path(files["post"]).name)
                                          .group(1), "%Y%m%dT%H%M%S")
                same = [i for i in range(len(t)) if t[i].date() == pt.date()]
                drop = set(same) - {min(same, key=lambda i: abs((t[i] - pt).total_seconds()))} \
                    if same else set()
                o = np.array([i for i in np.argsort(t) if i not in drop], dtype=int)
                a = a[o]
                d = np.array([(t[i].date() - dt.date(1970, 1, 1)).days for i in o])
                x = np.where(a > 0, np.round(decode(a) * 100), -32768).astype(np.int16)
                w = Window(col, row, 64, 64)
                with rasterio.open(files["label"]) as r:
                    ys.append(r.read(1, window=w).astype(np.uint8))
                pp, dd = [], []
                for k in ("pre", "post"):
                    with rasterio.open(files[k]) as r:
                        db, ok = to_db(r.read(window=w))
                    pp.append(np.where(np.asarray(ok), (np.asarray(db) * 100).round(), -32768).astype(np.int16))
                    dd.append(days(_DATE.search(Path(files[k]).name).group(1)))
                gs.append(np.stack(pp))
                fx.write(x.tobytes())
                recs.append(dict(chip=c, off=off, A=len(d), post=dd[1], event=ev[tile],
                                 pre=dd[0], day=d.tolist(), orbit=[0] * len(d)))
                off += len(d)
        np.save(CACHE / f"{split}.y.npy", np.stack(ys) if ys else np.zeros((0, 64, 64), np.uint8))
        np.save(CACHE / f"{split}.geoid.npy", np.stack(gs) if gs else np.zeros((0, 2, 2, 64, 64), np.int16))
        (CACHE / f"{split}.json").write_text(json.dumps(recs))
        has_post = np.mean([r["post"] in r["day"] for r in recs]) if recs else 0
        print(f"{split}: {len(recs)} chips, {off} frames, post date in series {has_post:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
