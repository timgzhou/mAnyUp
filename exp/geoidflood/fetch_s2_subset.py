"""GEOID-Flood pre-event Sentinel-2 L2A composites (s2l2a) for a SUBSET of tiles, from the HF shards.

The dataset ships s2l2a only as ~2 GB tar shards (65 for the main tree, 127 GB). The shard index lists each
shard's members, so only shards holding a wanted tile are downloaded; of each, only the wanted tiles are
extracted (canonical layout <dest>/<event>/s2l2a/<tile>_s2l2a_pre_<time>.tif), then the shard is deleted.

Wanted tiles (2026-11-21, GEOID paper baselines with S2 pre, see memory geoid-paper-baselines): every tile of
the 512-px same-scene tile cache (data/GEOID-Flood-tiles512-samescene/{train,val,test}.json) -- the tiles the
flood-tracking models train and test on.

    python -m exp.geoidflood.fetch_s2_subset [--dest data/GEOID-Flood-full/geoid-flood] [--shard i --num_shards n]
Resumable: a shard whose wanted tiles all exist is skipped.
"""
import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "links-ads/geoid-flood"
SRC = Path("data/GEOID-Flood-tiles512-samescene")


def wanted_tiles():
    out = set()
    for sp in ("train", "val", "test"):
        out |= {r["key"] for r in json.load(open(SRC / f"{sp}.json"))}
    return out


def tile_of(member):                       # EMSR162-1/s2l2a/EMSR162-1-1_s2l2a_pre_2016....tif -> EMSR162-1-1
    return member.split("/")[-1].split("_s2l2a")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/GEOID-Flood-full/geoid-flood")
    ap.add_argument("--staging", default="data/.s2_staging")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    a = ap.parse_args()
    dest, want = Path(a.dest), wanted_tiles()
    idx = json.load(gzip.open(hf_hub_download(repo_id=REPO, filename="shard_index.json.gz", repo_type="dataset")))
    shards = [s for s in idx["shards"] if s["path"].startswith("geoid-flood/shards/") and "/s2l2a/" in s["path"]]
    shards = [s for s in shards if any(tile_of(m) in want for m in s["members"])][a.shard::a.num_shards]
    print(f"{len(want)} wanted tiles; {len(shards)} shards for this worker", flush=True)
    for s in shards:
        mem = [m for m in s["members"] if tile_of(m) in want]
        if all((dest / m).exists() for m in mem):
            print("skip (done)", s["path"], flush=True)
            continue
        stage = Path(a.staging) / f"w{a.shard}"
        p = Path(hf_hub_download(repo_id=REPO, filename=s["path"], repo_type="dataset", local_dir=str(stage)))
        keep = set(mem)
        n = 0
        with tarfile.open(p) as tar:
            for info in tar:
                if info.name not in keep or not info.isreg() or ".." in info.name or info.name.startswith("/"):
                    continue
                out = dest / info.name
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".part")
                with tar.extractfile(info) as src, open(tmp, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                tmp.replace(out)
                n += 1
        p.unlink()
        print(f"{s['path']}: kept {n}/{s['n_members']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
