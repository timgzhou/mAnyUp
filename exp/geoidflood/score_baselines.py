"""Score the GEOID paper baselines (exp/geoidflood/paper_baselines.py predictions) with the flood-tracking metrics
of exp.geoidchange.tiletrack (3-class mIoU, per-class IoU, boundary IoU via tiletrack.biou_counts), on a COMMON
set of test quadrants: those every scored run has a prediction for AND that MiSTR scores with the labelled date at
timestep K (LongTrack test feasibility, default K = 12). Writes the common key list so MiSTR can be re-scored on
exactly the same quadrants (trackN_rescore keys=<file>).

    python -m exp.geoidflood.score_baselines [k=12 runs=gfb_early_s1_curated_s0,...]
      -> results/geoidflood_baselines/scores.jsonl, results/geoidflood_baselines/common_keys_k<K>.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from exp.geoidchange import tiletrack as tt

OUT = Path("results/geoidflood_baselines")
TILES = Path("data/GEOID-Flood-tiles512-samescene")
C, IGN = 3, 255


def mistr_keys(k):
    L = tt.LongTrack
    L.root, L.min_hist, L.near_days, L.ref_n, L.mix_p = "data/GEOID-Flood-tileseries-long2/cache", 30.0, 30.0, 0, 0.0
    ds = L("test", k + 1, ks=[k])
    return {(r["key"], int(r["quad"])) for r in ds.recs}


def score(pred, ylab, bs=32):
    """pred, ylab: lists of (H, W) arrays, 255 = unlabelled (-> -1, the tiletrack convention: no contours there)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cm = np.zeros((C, C))
    bi, bu = np.zeros(C), np.zeros(C)
    for i in range(0, len(pred), bs):
        p = torch.from_numpy(np.stack(pred[i:i + bs]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack(ylab[i:i + bs]).astype(np.int64)).to(dev)
        y[y == IGN] = -1
        ok = y >= 0
        cm += torch.bincount(y[ok] * C + p[ok], minlength=C * C).reshape(C, C).cpu().numpy()
        i_, u_ = tt.biou_counts(p, y, C)
        bi, bu = bi + np.asarray(i_), bu + np.asarray(u_)
    tp = np.diag(cm)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    b = bi / np.maximum(bu, 1)
    return dict(miou=round(100 * float(iou.mean()), 2), iou_cls=[round(100 * float(x), 2) for x in iou],
                biou_cls=[round(100 * float(x), 2) for x in b], flood_iou=round(100 * float(iou[2]), 2),
                flood_biou=round(100 * float(b[2]), 2))


def check_labels(common, ylab, k, n=50):
    """Same labels as MiSTR's LongTrack cache (tiletrack maps 255 -> -1)."""
    L = tt.LongTrack
    L.root, L.min_hist, L.near_days, L.ref_n, L.mix_p = "data/GEOID-Flood-tileseries-long2/cache", 30.0, 30.0, 0, 0.0
    ds = L("test", k + 1, ks=[k])
    at = {(r["key"], int(r["quad"])): r for r in ds.recs}
    bad = 0
    for c, y in list(zip(common, ylab))[:n]:
        yl = np.asarray(ds.Y[at[c]["rec"]])
        bad += int(not np.array_equal(yl, y))
    print(f"label check vs LongTrack cache: {bad}/{min(n, len(common))} differ", flush=True)


def main(a):
    kw = dict(x.split("=", 1) for x in a)
    k = int(kw.get("k", 12))
    runs = kw["runs"].split(",") if kw.get("runs") else sorted(Path(p).parent.name for p in glob.glob(f"{OUT}/gfb_*/pred_test.npz"))
    runs = [r for r in runs if not r.endswith("_smoke")]
    P = {r: np.load(OUT / r / "pred_test.npz") for r in runs}
    if kw.get("keys"):                               # reuse the frozen common set (one job per run)
        common = [tuple(x) for x in json.load(open(kw["keys"]))]
        common = [(str(a_), int(b_)) for a_, b_ in common]
    else:
        common = mistr_keys(k)
        for z in P.values():
            common &= {(str(a_), int(b_)) for a_, b_ in zip(z["key"], z["quad"])}
        common = sorted(common)
        json.dump(common, open(OUT / f"common_keys_k{k}.json", "w"))
    tiles = json.load(open(TILES / "test.json"))
    idx = {(t["key"], int(t["quad"])): i for i, t in enumerate(tiles)}
    Y = np.load(TILES / "test.y.npy", mmap_mode="r")
    ylab = [np.asarray(Y[idx[c]]) for c in common]
    if kw.get("check", "0") == "1":
        check_labels(common, ylab, k)
    print(f"common quadrants: {len(common)} (MiSTR t={k} feasible and predicted by all {len(runs)} runs)")
    with open(OUT / "scores.jsonl", "a") as f:
        for r, z in P.items():
            pos = {(str(a_), int(b_)): j for j, (a_, b_) in enumerate(zip(z["key"], z["quad"]))}
            arr = z["pred"]                                  # decompress ONCE (npz re-reads on every access)
            pr = [arr[pos[c]] for c in common]
            s = dict(run=r, k=k, n=len(common), **score(pr, ylab))
            f.write(json.dumps(s) + "\n")
            json.dump(s, open(OUT / r / f"score_k{k}.json", "w"))
            print(f"{r:36s} mIoU {s['miou']:5.1f}  flood IoU {s['flood_iou']:5.1f}  flood bIoU {s['flood_biou']:5.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
