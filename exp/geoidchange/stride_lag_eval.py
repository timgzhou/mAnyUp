"""Strided fixed-res baselines WITHOUT the event anchor: in deployment the stride phase is unknown, so the labelled
date is the latest kept pass only 1 time in `stride`. For lag j in 0..stride-1 the last kept pass at or before the
event is j passes (12 j d) earlier; its prediction is scored against the event label (what an operator has on the
labelled date). The mean over lags = a random phase. Test series, event at ks 8..24 as round N.

    python -m exp.geoidchange.stride_lag_eval NAME PS STRIDE [seed=0]
      -> results/geoidchange/stride_lag.jsonl
"""
import json
import sys

import torch

from exp.geoidchange import tiletrack as tt


def main(a):
    name, ps, st = a[0], int(a[1]), int(a[2])
    kw = dict(x.split("=", 1) for x in a[3:])
    seed = int(kw.get("seed", 0))
    L = tt.LongTrack
    L.root, L.stride, L.min_hist, L.near_days, L.ref_n = "data/GEOID-Flood-tileseries-long2/cache", st, 30.0, 30.0, 0
    L.mix_p = 0.0
    net = tt.EventTrack(ps, 32, "self", 3).cuda().eval()
    net.load_state_dict(torch.load(f"checkpoints/geoidchange/{name}_s{seed}.pt", map_location="cuda"))
    net.q_unit, net.ref_n = "abs", 0
    out = {"name": name, "seed": seed, "stride": st, "lags": {}}
    ds = L("test", 32, ks=[8, 12, 16, 20, 24])
    for lag in range(st):
        L.lag = lag
        r = tt.evaluate(net, ds, [], 0)["none"]
        out["lags"][lag] = {"miou": r["miou"], "biou": r["biou"], "iou_flood": r["iou"]}
        print(name, "lag", lag, round(r["miou"], 4), round(r["biou"], 4), round(r["iou"], 4), flush=True)
    m = out["lags"]
    out["random_phase"] = {k: sum(v[k] for v in m.values()) / st for k in ("miou", "biou", "iou_flood")}
    print(name, "random phase", {k: round(v, 4) for k, v in out["random_phase"].items()}, flush=True)
    with open("results/geoidchange/stride_lag.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
