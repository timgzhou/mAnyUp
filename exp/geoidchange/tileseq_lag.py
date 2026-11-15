"""Where do the temporal picks of a tileseq checkpoint land? Per test sample: the picked pass t*,
the post position, and the IoU of EVERY pass's coarse map against the label (by offset from post).

    python -m exp.geoidchange.tileseq_lag ckpt=checkpoints/geoidchange/ts_fix64_s0.pt lr_ps=64
-> results/geoidchange/tileseq_lag.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp.geoidchange.harness import OUT
from exp.geoidchange.tileseq import EventSeq, Series, collate, vv_drop_pick


def counts(p, y):
    ok = y >= 0
    return np.array([((p == 1) & (y == 1) & ok).sum(), ((p == 1) & (y == 0) & ok).sum(),
                     ((p == 0) & (y == 1) & ok).sum()], np.int64)


@torch.no_grad()
def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    lr_ps, split = int(kw.get("lr_ps", 64)), kw.get("split", "test")
    net = EventSeq(lr_ps, 32, "diff").cuda().eval()
    net.load_state_dict(torch.load(kw["ckpt"], map_location="cuda"))
    ds = Series(split, 8)
    lag_pick, lag_vv = defaultdict(int), defaultdict(int)
    by_off = defaultdict(lambda: np.zeros(3, np.int64))       # offset from post -> tp, fp, fn
    mass_by_off = defaultdict(list)                            # mean flood prob by offset
    picked_wrong_vs_post = [np.zeros(3, np.int64), np.zeros(3, np.int64)]
    n = 0
    for s, d, v, post, y, vv, _ in DataLoader(ds, batch_size=8, num_workers=6, collate_fn=collate):
        out, m0, m, ts, _, _ = net(s, d, v, post, "score", 0)
        pred = m.argmax(2).cpu().numpy()                       # (B, T-1, H, W)
        prob = m.float().softmax(2)[:, :, 1].mean((2, 3)).cpu().numpy()
        yn, ts, post = y.numpy(), ts.cpu().numpy(), post.numpy()
        pv = vv_drop_pick(vv, v).numpy()
        for b in range(len(yn)):
            lag_pick[int(ts[b] - post[b])] += 1
            lag_vv[int(pv[b] - post[b])] += 1
            for t in range(1, 9 - 1 + 0):
                if t > pred.shape[1]:
                    break
                by_off[t - int(post[b])] += counts(pred[b, t - 1], yn[b])
                mass_by_off[t - int(post[b])].append(float(prob[b, t - 1]))
            if ts[b] != post[b]:
                picked_wrong_vs_post[0] += counts(pred[b, ts[b] - 1], yn[b])
                picked_wrong_vs_post[1] += counts(pred[b, post[b] - 1], yn[b])
            n += 1
    iou = lambda c: round(float(c[0] / max(c.sum(), 1)), 4)
    res = {"ckpt": kw["ckpt"], "split": split, "n": n,
           "pick_lag": {k: round(v / n, 4) for k, v in sorted(lag_pick.items())},
           "vvdrop_lag": {k: round(v / n, 4) for k, v in sorted(lag_vv.items())},
           "iou_by_offset": {k: iou(c) for k, c in sorted(by_off.items())},
           "flood_mass_by_offset": {k: round(float(np.mean(v)), 4) for k, v in sorted(mass_by_off.items())},
           "wrong_picks_iou_at_pick": iou(picked_wrong_vs_post[0]),
           "wrong_picks_iou_at_post": iou(picked_wrong_vs_post[1])}
    print(json.dumps(res, indent=1), flush=True)
    open(f"{OUT}/tileseq_lag.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
