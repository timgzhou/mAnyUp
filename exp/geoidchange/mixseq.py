"""Spatial mixed resolution on the GRD series (segmentation at GEOID's post date).

Pass 1: the sequence (K pre-event dates + post) at lr_ps, the change map = head(f_post -
mean f_pre) per token. Selected windows (entropy of that map; random as a control) get a crop
token at EVERY date of the sequence (attn cross_hr: crops read the season-level tokens and each
other); the window's map = head(crop_post - mean crop_pre), area-pooled to the crop, replacing
the coarse logits there. Sequences as exp.geoidchange.seqseg (pos=preev, ctx=K).

    GEOIDCHANGE_ROOT=data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366 \\
        python -m exp.geoidchange.mixseq name=x sel=entropy q=0.25 crop=8 ctx=7
"""
import json
import os
import logging
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from exp.geoidchange.harness import (DARK_FLOOR, CE_W, INP, MODEL_SIZE_TO_ID, OUT, Cfg, Chips, IoU,
                                     OlmoEarthEncoder, Train, WithCodes, collate, eval_ids,
                                     to_sample)
from exp.geoidchange.seqseg import sequence
from manyup.encoders.olmoearth import _spatial_size, crop_patches
from manyup.inject import MixedResOE

logging.disable(logging.INFO)


TARGET = "flood"     # flood (GEOID class 2) | water (permanent water U flood: no AEF permanent-water cut)


def labels(c, i):
    """Chip i's target map: 1 / 0 / -1 ignored."""
    if TARGET == "flood":
        return c.label(i)
    y = np.asarray(c.Y[i])
    t = np.isin(y, (1, 2)).astype(np.int64)
    t[y == 255] = -1
    return t


class MixSeq(nn.Module):
    def __init__(self, lr_ps=16, crop=8, head_in="diff", n_cls=2):
        super().__init__()
        enc = OlmoEarthEncoder(MODEL_SIZE_TO_ID["tiny"], INP, 16, 64, name="tiny").encoder
        self.mix = MixedResOE(enc, 0, "center", lr_ps, attn="cross_hr")
        self.lr_ps, self.crop, self.head_in = lr_ps, crop, head_in
        # diff: head(post - mean pre); cat: head([post, post - mean pre]) (water is visible at post
        # alone, permanent water has no change); self: head(post) (no reference, change from the attention)
        self.n_cls = n_cls
        self.head = nn.Linear(enc.embedding_size * (2 if head_in == "cat" else 1), n_cls * 16 * 16)
        nn.init.zeros_(self.head.weight)

    def feat(self, post, ref):
        if self.head_in == "self":
            return post
        return torch.cat([post, post - ref], -1) if self.head_in == "cat" else post - ref

    def tok2map(self, d, ps):
        m = self.head(d).view(-1, self.n_cls, 16, 16)
        if ps > 16:                     # ps32: the 16 x 16 logits per token, upsampled
            return F.interpolate(m, size=(ps, ps), mode="bilinear", align_corners=False)
        return F.avg_pool2d(m, 16 // ps) if ps < 16 else m

    def forward(self, s, days, valid, post, sel="entropy", q=0.25):
        """s: (B, T) sequence, valid (B, T), post (B,) index of the post frame."""
        s = s._replace(**{k: v.cuda(non_blocking=True) for k, v in s._asdict().items()
                          if v is not None})
        days, valid, post = days.cuda(), valid.cuda(), post.cuda()
        rel = (days - days[:, :1]).float() / 6                              # time axis, as seqseg
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr = self.mix.embed(s, self.lr_ps, times=rel)
            enc = self.mix.lr_trace(lr)
        f = lr.pooled(enc[1]).float()                                       # (B, T, h, w, D)
        B, T, h, w, D = f.shape
        bi = torch.arange(B, device=f.device)
        pre = (valid & (torch.arange(T, device=f.device)[None] != post[:, None])).float()
        ref = (f * pre[:, :, None, None, None]).sum(1) / pre.sum(1).clamp(min=1)[:, None, None, None]
        P = self.lr_ps
        m0 = self.tok2map(self.feat(f[bi, post], ref).reshape(B * h * w, -1), P)
        m0 = m0.view(B, h, w, 2, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, 2, h * P, w * P)
        H = _spatial_size(s)
        lo = (h * P - H) // 2           # lr_ps not dividing the tile: embed padded it, centred
        if lo or h * P != H:
            m0 = m0[:, :, lo:lo + H, lo:lo + H]
        lr_tokens = int(valid.sum()) * h * w
        if q <= 0:
            return m0, m0, lr_tokens, 0
        cp = self.crop
        with torch.no_grad():
            lp = m0.float().log_softmax(1)
            u = -(lp.exp() * lp).sum(1) if sel == "entropy" else torch.rand_like(m0[:, 0].float())
            win = F.avg_pool2d(u[:, None], cp)[:, 0]
            W = win.shape[-1]
            k = max(1, round(q * W * W))
            idx = win.flatten(1).topk(k, 1).indices                         # (B, k)
        # every (window, valid date): one crop token
        wb = bi.repeat_interleave(k)                                        # window -> sample
        wy, wx = (idx.flatten() // W) * cp, (idx.flatten() % W) * cp
        nwin = len(wb)
        vt = valid[wb]                                                      # (nwin, T)
        ci, ct = vt.nonzero(as_tuple=True)                                  # crop -> window, date
        bb, yy, xx = wb[ci], wy[ci], wx[ci]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hr = self.mix.embed(crop_patches(s, bb, ct, yy, xx, cp, pixels=True), cp,
                                slot=rel[bb, ct], py=yy + lo, px=xx + lo)
            _, (hx,) = self.mix.tail_multi(lr, [(hr, bb)], enc)
        hf = hr.pooled(hx).float()[:, 0, 0, 0]                              # (N, D)
        is_post = ct == post[bb]
        pre_sum = torch.zeros(nwin, D, device=hf.device).index_add_(0, ci[~is_post], hf[~is_post])
        pre_n = torch.zeros(nwin, device=hf.device).index_add_(0, ci[~is_post],
                                                               torch.ones_like(ci[~is_post], dtype=torch.float))
        post_f = torch.zeros(nwin, D, device=hf.device).index_add_(0, ci[is_post], hf[is_post])
        cm = self.tok2map(self.feat(post_f, pre_sum / pre_n.clamp(min=1)[:, None]), cp)   # (nwin, 2, cp, cp)
        ar = torch.arange(cp, device=f.device)
        r = wy[:, None, None] + ar[None, :, None]
        c = wx[:, None, None] + ar[None, None, :]
        out = m0.permute(0, 2, 3, 1).clone()
        out[wb[:, None, None], r, c] = cm.permute(0, 2, 3, 1).to(out.dtype)
        return out.permute(0, 3, 1, 2), m0, lr_tokens, len(ci)


@torch.no_grad()
def evaluate(net, cfg, split, sel, q, n=3000, bs=64):
    c = Chips(split)
    net.eval()
    io, io0, lr_t, cr_t, used = IoU(), IoU(), 0, 0, 0
    items = [(i, *s) for i in eval_ids(c, n) if (s := sequence(c, i, cfg)) is not None]
    for k in range(0, len(items), bs):
        part = items[k:k + bs]
        T = max(len(it[2]) for it in part)
        x = np.zeros((len(part), T, 2, 64, 64), np.float32)
        d = np.zeros((len(part), T), np.int64)
        v = np.zeros((len(part), T), bool)
        for j, (i, a, dd, _) in enumerate(part):
            x[j, :len(dd)], d[j, :len(dd)], v[j, :len(dd)] = a, dd, True
            d[j, len(dd):] = dd[-1]
        post = torch.tensor([len(it[2]) - 1 for it in part])
        out, m0, lt, ct = net(to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v), post,
                              sel, q)
        y = np.stack([labels(c, i) for i, *_ in part])
        io.add(out.argmax(1).cpu().numpy(), y)
        io0.add(m0.argmax(1).cpu().numpy(), y)
        lr_t, cr_t, used = lr_t + lt, cr_t + ct, used + len(part)
    return round(io.get(), 4), round(io0.get(), 4), round(lr_t / used, 1), round(cr_t / used, 1)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    sel, q, crop = kw.get("sel", "entropy"), float(kw.get("q", .25)), int(kw.get("crop", 8))
    lr_ps, ep, start = int(kw.get("lr_ps", 16)), int(kw.get("epochs", 6)), int(kw.get("start", 2))
    seed, ctx, bs = int(kw.get("seed", 0)), int(kw.get("ctx", 7)), int(kw.get("bs", 32))
    cfg = Cfg(mode="pair", neg_p=0.0, pos="preev", ctx=ctx, ref="mean", time="days", seed=seed)
    global TARGET
    TARGET = kw.get("target", "flood")
    head_in = kw.get("head_in", "cat" if TARGET == "water" else "diff")
    # eval_every=E: val IoU every E epochs, the best state is kept and evaluated (longer runs)
    ev_every = int(kw.get("eval_every", 0))
    torch.manual_seed(seed)
    net = MixSeq(lr_ps, crop, head_in).cuda()
    # warm start: init=<ckpt> of a crop-free run (q=0) of the same net; crops train from epoch 1,
    # whole net at 1e-4. m0loss=<w>: + w * CE on the coarse map over the full chip (the blended
    # loss leaves it unsupervised inside the crop windows). detach=1: crop gradients stop at the
    # coarse tokens (the shared blocks still get them).
    init, m0w = kw.get("init", ""), float(kw.get("m0loss", 0))
    net.mix.detach_lr = kw.get("detach", "0") == "1"
    if init:
        net.load_state_dict(torch.load(init, map_location="cuda"))
        start = 0
    dl = DataLoader(WithCodes(Train(Chips("train"), cfg)), batch_size=bs, shuffle=True,
                    num_workers=7, collate_fn=collate, drop_last=True, persistent_workers=True,
                    pin_memory=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4 if init else 1e-3)
    tc = Chips("train")                      # class weights (2p, 2(1 - p)) from the train target
    yy = np.stack([labels(tc, i) for i in range(0, len(tc.recs), 7)])
    p1 = float((yy == 1).sum() / max((yy >= 0).sum(), 1))
    w = torch.tensor([2 * p1, 2 * (1 - p1)]).float().cuda() if TARGET != "flood" else torch.tensor(CE_W).cuda()
    best, curve = (-1.0, 0, None), []
    t0 = time.time()
    for e in range(ep):
        net.mix.encoder.requires_grad_(e >= 1 or bool(init))
        if e == 1 and not init:
            for g in opt.param_groups:
                g["lr"] = 1e-4
        net.train()
        ls, n = 0.0, 0
        for s, days, valid, pairs, lab, y, wc, y3 in dl:
            keep = lab[:, 0] == 1                      # positives only (seqseg: neg_p = 0)
            if not keep.any():
                continue
            if TARGET == "water":
                y = torch.where(y3 == 255, -1, ((y3 == 1) | (y3 == 2)).long())
            out, m0, _, _ = net(s, days, valid, pairs[:, 0, 1], sel, q if e >= start else 0.0)
            loss = F.cross_entropy(out.float(), y.cuda(), weight=w, ignore_index=-1)
            if m0w and out is not m0:
                loss = loss + m0w * F.cross_entropy(m0.float(), y.cuda(), weight=w, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ls, n = ls + loss.item(), n + 1
        msg = ""
        if ev_every and ((e + 1) % ev_every == 0 or e + 1 == ep):
            v = evaluate(net, cfg, "val", sel, q if e >= start else 0.0, n=4000)[0]
            curve.append((e + 1, v))
            msg = f" val {v:.4f}"
            if v > best[0]:
                best = (v, e + 1, {k: t.detach().clone() for k, t in net.state_dict().items()})
        print(f"[{kw.get('name')}] epoch {e + 1}/{ep} loss {ls / max(n, 1):.4f}{msg} "
              f"{time.time() - t0:.0f}s", flush=True)
    if best[2] is not None:
        net.load_state_dict(best[2])
    if kw.get("save"):
        os.makedirs(os.path.dirname(kw["save"]) or ".", exist_ok=True)
        torch.save(net.state_dict(), kw["save"])
    res = {"dark_floor": DARK_FLOOR, "name": kw.get("name"), "sel": sel, "q": q, "crop": crop, "lr_ps": lr_ps, "ctx": ctx,
           "seed": seed, "epochs": ep, "init": init, "m0loss": m0w, "detach": net.mix.detach_lr,
           "target": TARGET, "head_in": head_in, "root": os.path.basename(os.environ.get("GEOIDCHANGE_ROOT", "")),
           "best_epoch": best[1], "curve": curve}
    for split in kw.get("splits", "val,test").split(","):
        iou, iou0, lt, ct = evaluate(net, cfg, split, sel, q, n=1500 if split == "train" else 4000)
        res.update({split: iou, f"{split}_lr": iou0, "lr_tokens": lt, "crop_tokens": ct})
    print(json.dumps(res), flush=True)
    open(f"{OUT}/mixseq.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
