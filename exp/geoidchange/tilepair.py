"""Fixed vs spatial-only mixed resolution on SAME-SCENE 512 px GEOID tile pairs (exp.geoidchange.tilecache).

The model is exp.geoidchange.mixseq.MixSeq on a 2-date sequence (GEOID's pre, post): coarse pass at
lr_ps, map = head(f_post - f_pre) (flood) or head([f_post, f_post - f_pre]) (water); selected
crop windows (entropy of the coarse map / random) get a crop token at both dates, crop map
replaces the coarse logits there. Train: random flips / 90-degree rotations; val every
eval_every epochs, the best state kept (and saved). Same flags as mixseq (target, init, m0loss,
sel, q, crop, lr_ps, epochs, eval_every, save, seed, bs).

    python -m exp.geoidchange.tilepair name=x lr_ps=32 q=0 target=flood epochs=30 eval_every=2
-> results/geoidchange/tilepair.jsonl
"""
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from exp.geoidchange.harness import OUT, IoU, to_sample
from exp.geoidchange.mixseq import MixSeq

logging.disable(logging.INFO)
ROOT = os.environ.get("GEOIDTILE_ROOT", "data/GEOID-Flood-tiles512-samescene")
S = 512
NODATA = -32768
DB_FLOOR = -50.0


class Tiles(Dataset):
    def __init__(self, split, target="flood", augment=False):
        self.recs = json.load(open(f"{ROOT}/{split}.json"))
        self.X = np.memmap(f"{ROOT}/{split}.x", dtype=np.int16, mode="r").reshape(-1, 2, 2, S, S)
        self.Y = np.load(f"{ROOT}/{split}.y.npy", mmap_mode="r")
        self.target, self.augment = target, augment

    def __len__(self):
        return len(self.recs)

    def label(self, i):
        y = np.asarray(self.Y[i])
        t = (y == 2) if self.target == "flood" else ((y == 1) | (y == 2))
        t = t.astype(np.int64)
        t[y == 255] = -1
        return t

    def __getitem__(self, i):
        a = np.asarray(self.X[i])
        x = a.astype(np.float32) / 100
        ok = a != NODATA
        # one band missing, the other valid = clipped dark (GRD floor), else the frame median
        one = ok.any(1, keepdims=True) & ~ok
        x[one] = DB_FLOOR
        ok = ok | one
        for t in range(2):
            for b in range(2):
                bad = ~ok[t, b]
                if bad.any():
                    x[t, b][bad] = np.median(x[t, b][~bad]) if (~bad).any() else DB_FLOOR
        y = self.label(i)
        if self.augment:
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (2, 3)), np.rot90(y, k, (0, 1))
            if np.random.rand() < 0.5:
                x, y = x[..., ::-1], y[..., ::-1]
            x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        return x, np.array(self.recs[i]["days"], np.int64), y


def collate(items):
    x = np.stack([it[0] for it in items])
    d = np.stack([it[1] for it in items])
    v = np.ones(d.shape, bool)
    return to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v), \
        torch.from_numpy(np.stack([it[2] for it in items]))


@torch.no_grad()
def evaluate(net, ds, sel, q, bs=8):
    net.eval()
    io, io0, lt, ct, n = IoU(), IoU(), 0, 0, 0
    dl = DataLoader(ds, batch_size=bs, num_workers=6, collate_fn=collate)
    post = None
    for s, d, v, y in dl:
        if post is None or len(post) != len(y):
            post = torch.ones(len(y), dtype=torch.long)
        out, m0, a, b = net(s, d, v, post, sel, q)
        io.add(out.argmax(1).cpu().numpy(), y.numpy())
        io0.add(m0.argmax(1).cpu().numpy(), y.numpy())
        lt, ct, n = lt + a, ct + b, n + len(y)
    return round(io.get(), 4), round(io0.get(), 4), round(lt / n, 1), round(ct / n, 1)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    sel, q, crop = kw.get("sel", "entropy"), float(kw.get("q", 0.25)), int(kw.get("crop", 16))
    lr_ps, ep, seed = int(kw.get("lr_ps", 32)), int(kw.get("epochs", 30)), int(kw.get("seed", 0))
    bs, target = int(kw.get("bs", 8)), kw.get("target", "flood")
    ev_every, init, m0w = int(kw.get("eval_every", 2)), kw.get("init", ""), float(kw.get("m0loss", 0))
    head_in = kw.get("head_in", "cat" if target == "water" else "diff")
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = MixSeq(lr_ps, crop, head_in).cuda()
    if init:
        net.load_state_dict(torch.load(init, map_location="cuda"))
    tr = Tiles("train", target, augment=True)
    va, te = Tiles("val", target), Tiles("test", target)
    yy = np.stack([tr.label(i)[::8, ::8] for i in range(0, len(tr), 3)])
    p1 = float((yy == 1).sum() / max((yy >= 0).sum(), 1))
    w = torch.tensor([2 * p1, 2 * (1 - p1)]).float().cuda()
    dl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=7, collate_fn=collate,
                    drop_last=True, persistent_workers=True, pin_memory=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4 if init else 1e-3)
    best, curve, t0 = (-1.0, 0, None), [], time.time()
    post = torch.ones(bs, dtype=torch.long)
    for e in range(ep):
        net.mix.encoder.requires_grad_(e >= 1 or bool(init))
        if e == 1 and not init:
            for g in opt.param_groups:
                g["lr"] = 1e-4
        net.train()
        ls, n = 0.0, 0
        for s, d, v, y in dl:
            out, m0, _, _ = net(s, d, v, post, sel, q)
            y = y.cuda()
            loss = F.cross_entropy(out.float(), y, weight=w, ignore_index=-1)
            if m0w and out is not m0:
                loss = loss + m0w * F.cross_entropy(m0.float(), y, weight=w, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ls, n = ls + loss.item(), n + 1
        msg = ""
        if ev_every and ((e + 1) % ev_every == 0 or e + 1 == ep):
            v_ = evaluate(net, va, sel, q)[0]
            curve.append((e + 1, v_))
            msg = f" val {v_:.4f}"
            if v_ > best[0]:
                best = (v_, e + 1, {k: t.detach().clone() for k, t in net.state_dict().items()})
        print(f"[{kw.get('name')}] epoch {e + 1}/{ep} loss {ls / max(n, 1):.4f}{msg} "
              f"{time.time() - t0:.0f}s", flush=True)
    if best[2] is not None:
        net.load_state_dict(best[2])
    if kw.get("save"):
        os.makedirs(os.path.dirname(kw["save"]) or ".", exist_ok=True)
        torch.save(net.state_dict(), kw["save"])
    res = {"name": kw.get("name"), "target": target, "head_in": head_in, "sel": sel, "q": q,
           "crop": crop, "lr_ps": lr_ps, "seed": seed, "epochs": ep, "init": init, "m0loss": m0w,
           "best_epoch": best[1], "curve": curve, "root": os.path.basename(ROOT)}
    tr_eval = torch.utils.data.Subset(Tiles("train", target), list(range(0, len(tr), max(1, len(tr) // 400))))
    for split, ds in (("val", va), ("test", te), ("train", tr_eval)):
        iou, iou0, lt, ct = evaluate(net, ds, sel, q)
        res.update({split: iou, f"{split}_lr": iou0, "lr_tokens": lt, "crop_tokens": ct})
    print(json.dumps(res), flush=True)
    open(f"{OUT}/tilepair.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
