"""Measured inference MACs per sample of every tile-pair configuration (exp.geoidchange.tilepair).

One forward pass of exp.geoidchange.mixseq.MixSeq on val 512 px pairs, traced with
exp.bench.flop_trace.count_macs (linear / conv / einsum + FlashAttention, MAC = multiply-add),
for each (lr_ps, crop, q) present in results/geoidchange/tilepair.jsonl. The crop count is
fixed (round(q * windows)), so entropy and random cost the same; the entropy map is elementwise
(not counted). Untrained weights: cost does not depend on them.

    python -m exp.geoidchange.tilepair_flops        -> results/geoidchange/tilepair_flops.csv
"""
import csv
import json

import torch
from torch.utils.data import DataLoader

from exp.bench.flop_trace import count_macs
from exp.geoidchange.harness import OUT
from exp.geoidchange.mixseq import MixSeq
from exp.geoidchange.tilepair import Tiles, collate


@torch.no_grad()
def main():
    rows = [json.loads(l) for l in open(f"{OUT}/tilepair.jsonl") if "smoke" not in l]
    cfgs = sorted({(r["lr_ps"], r["crop"] if r["q"] > 0 else 0, r["q"]) for r in rows})
    B = 4
    s, d, v, _ = next(iter(DataLoader(Tiles("val"), batch_size=B, collate_fn=collate)))
    post = torch.ones(B, dtype=torch.long)
    out = []
    for lr, cp, q in cfgs:
        net = MixSeq(lr, cp or 16, "diff").cuda().eval()
        net(s, d, v, post, "entropy", q)                      # warm-up
        with count_macs() as c:
            _, _, a, b = net(s, d, v, post, "entropy", q)
        out.append({"lr_ps": lr, "crop": cp, "q": q, "gmac": round(c.total / B / 1e9, 3),
                    "lr_tokens": a / B, "crop_tokens": b / B, "max_seq": c.max_seq})
        print(out[-1], flush=True)
    with open(f"{OUT}/tilepair_flops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
