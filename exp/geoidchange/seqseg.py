"""Segmentation only (no dating): does seeing earlier dates help the flood map at the post date?

The sequence is K + 1 pre-event dates (the last ones on or before event - 6 d, pos=preev) or the
dates right before post (pos=prev), then the post date, encoded together; the diff head reads
f_post - mean(f_pre) (ref=mean) or f_post - f_last_pre (ref=prev). comp=K instead averages the
K pre dates in dB and encodes (composite, post). Trained on the post pair only (no negatives).

    python -m exp.geoidchange.seqseg name=x pos=preev ctx=3 ref=mean
"""
import json
import logging
import sys

import numpy as np
import torch

from exp.geoidchange.harness import DARK_FLOOR, geoid_sequence, OUT, Cfg, Chips, IoU, eval_ids, to_sample, train

logging.disable(logging.INFO)


def sequence(c, i, cfg):
    """The eval sequence of chip i (its fixed window) -> (frames, days) or None."""
    r = c.recs[i]
    w = c.good(i, c.window(i))
    days = r["day"][w]
    pi = np.nonzero(days == r["post"])[0]
    if not len(pi) or pi[0] == 0:
        return None
    b = int(pi[0])
    ai = b - 1
    if cfg.pos == "preev":
        pre = np.nonzero(days <= r["event"] - 6)[0]
        ai = int(pre[-1]) if len(pre) else b - 1
    if cfg.geoid:
        f, d = geoid_sequence(c, i, w, days, cfg.ctx, cfg.geoid)
        return f, d, len(d) - 1
    if cfg.comp:
        idx = list(range(max(0, ai - cfg.comp + 1), ai + 1)) + [b]
        a, _ = c.frames(i, w[idx])
        return np.stack([a[:-1].mean(0), a[-1]]), days[[ai, b]], len(idx) - 1
    idx = list(range(max(0, ai - cfg.ctx), ai + 1)) + [b]
    a, _ = c.frames(i, w[idx])
    return a, days[idx], len(idx) - 1


@torch.no_grad()
def evaluate(net, cfg, split, n=3000, bs=64):
    c = Chips(split, cfg.align)
    net.eval()
    io, used, npre = IoU(), 0, []
    items = []
    for i in eval_ids(c, n):
        s = sequence(c, i, cfg)
        if s is not None:
            items.append((i, *s))
    for k in range(0, len(items), bs):
        part = items[k:k + bs]
        T = max(len(it[2]) for it in part)
        x = np.zeros((len(part), T, 2, 64, 64), np.float32)
        d = np.zeros((len(part), T), np.int64)
        v = np.zeros((len(part), T), bool)
        pr = []
        for j, (i, a, dd, m) in enumerate(part):
            x[j, :len(dd)], d[j, :len(dd)], v[j, :len(dd)] = a, dd, True
            d[j, len(dd):] = dd[-1]
            pr.append([[len(dd) - 2, len(dd) - 1]])
            npre.append(m)
        f = net.encode(to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v))
        p = net.pairs(f, torch.tensor(pr), torch.from_numpy(v))[:, 0].argmax(1).cpu().numpy()
        io.add(p, np.stack([c.label(i) for i, *_ in part]))
        used += len(part)
    toks = (float(np.mean(npre)) + 1) * (64 // cfg.ps) ** 2           # tokens per sample
    return round(io.get(), 4), used, round(float(np.mean(npre)), 2), round(toks, 1)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    typed = {k: type(Cfg.__dataclass_fields__[k].default)(v) for k, v in kw.items()}
    cfg = Cfg(**{"mode": "pair", "neg_p": 0.0, "time": "days", **typed})
    net = train(cfg)
    res = {"dark_floor": DARK_FLOOR, "name": cfg.name, "ps": cfg.ps, "pos": cfg.pos, "ctx": cfg.ctx, "comp": cfg.comp, "ref": cfg.ref,
           "seed": cfg.seed}
    for split in ("val", "test"):
        res[split], res[f"{split}_chips"], res[f"{split}_npre"], res["tokens"] = \
            evaluate(net, cfg, split)
    print(json.dumps(res), flush=True)
    open(f"{OUT}/seqseg.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
