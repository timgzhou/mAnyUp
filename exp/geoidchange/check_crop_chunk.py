"""Check: causal_crops with attn=chunk (CrossMask, per-chunk mask, checkpointed) == the dense mask (eval mode).
    python -m exp.geoidchange.check_crop_chunk [ckpt=trkN_64c16_qr lr=64 crop=16 q=0.32 q_unit=abs n=24]"""
import sys

import torch
from torch.utils.data import DataLoader

from exp.geoidchange import tiletrack as tt


def main(kw):
    L = tt.LongTrack
    L.root, L.min_hist, L.ref_n = "data/GEOID-Flood-tileseries-long2/cache", 30.0, 0
    net = tt.EventTrack(int(kw.get("lr", 64)), int(kw.get("crop", 16)), "self", 3).cuda().eval()
    net.load_state_dict(torch.load(f"checkpoints/geoidchange/{kw.get('ckpt', 'trkN_64c16_qr')}_s0.pt",
                                   map_location="cuda"))
    net.q_unit, net.ref_n, net.budget_scope = kw.get("q_unit", "abs"), 0, "batch"
    q = float(kw.get("q", 0.32))
    ds = L("test", 32, n=int(kw.get("n", 24)), ks=[16])
    with torch.no_grad():
        for i, b in enumerate(DataLoader(ds, batch_size=8, collate_fn=tt.collate)):
            s, d, v, post = b[:4]
            tt.ATTN = "sdpa"
            o1, _, info = net(s, d, v, post, "joint", q)
            tt.ATTN = "chunk"
            o2, _, _ = net(s, d, v, post, "joint", q)
            print("batch", i, "crops", info["crops"], "max|diff|", float((o1 - o2).abs().max()),
                  "argmax agree", float((o1.argmax(2) == o2.argmax(2)).float().mean()), flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
