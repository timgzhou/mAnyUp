"""Old (dense timesteps 0-2 as reference) vs monthly-reference (RefTrack) test scores of every trkM_* checkpoint.

    python -m exp.geoidchange.tiletrack_ref_compare   (after: python -m exp.geoidchange.tiletrack evalref)
"""
import json
from collections import defaultdict

RES = "results/geoidchange"


def main():
    old = {}
    for line in open(f"{RES}/tiletrack.jsonl"):
        r = json.loads(line)
        if r["name"].startswith("trkM_"):
            for sel, v in r["test"].items():
                old[(r["name"], r["seed"], r["q"], sel)] = v            # last row wins (reruns)
    new = {}
    for line in open(f"{RES}/tiletrack_ref.jsonl"):
        r = json.loads(line)
        for sel, v in r["test"].items():
            new[(r["name"], r["seed"], r["q"], sel)] = v
    rows = defaultdict(list)
    for k, v in new.items():
        if k in old and k[3] in ("none", "joint"):
            rows[(k[0], k[2])].append((k[1], old[k], v))
    print(f"{'model':34s} {'q':>6s} {'seeds':>5s} | {'mIoU old':>8s} {'new':>6s} {'d':>6s} | "
          f"{'bIoU old':>8s} {'new':>6s} {'d':>6s} | {'flood IoU old':>13s} {'new':>6s}")
    for (name, q), v in sorted(rows.items(), key=lambda kv: (kv[0][0].replace("_cont", "~"), kv[0][1])):
        n = len(v)
        mo = sum(x[1]["miou"] for x in v) / n
        mn = sum(x[2]["miou"] for x in v) / n
        bo = sum(x[1]["biou"] for x in v) / n
        bn = sum(x[2]["biou"] for x in v) / n
        fo = sum(x[1]["iou"] for x in v) / n
        fn = sum(x[2]["iou"] for x in v) / n
        print(f"{name:34s} {q:6.4g} {n:5d} | {mo:8.3f} {mn:6.3f} {mn - mo:+6.3f} | {bo:8.3f} {bn:6.3f} "
              f"{bn - bo:+6.3f} | {fo:13.3f} {fn:6.3f}")


if __name__ == "__main__":
    main()
