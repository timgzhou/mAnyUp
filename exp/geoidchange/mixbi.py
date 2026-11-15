"""Part 1: spatial-only mixed resolution on GEOID's (pre, post) pair.

Pass 1 encodes both dates at ps_lr, head(post - pre) gives the change map. The most uncertain
windows (entropy of that map; random / label oracle as controls) get a crop token on BOTH dates;
crops read the season tokens and the other crops (attn cross_hr), the crop pair's difference goes
through the same head (area-pooled to the crop), and replaces the coarse logits there.

    python -m exp.geoidchange.mixbi name=m sel=entropy q=0.25 crop=8
"""
import logging
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from exp.geoidchange.harness import (water_loss, WithCodes, CE_W, DB_FLOOR, MODEL_SIZE_TO_ID, NODATA, Chips, Cfg, INP, IoU,
                                     OlmoEarthEncoder, Train, collate, eval_ids, to_sample)
from manyup.encoders.olmoearth import crop_patches
from manyup.inject import MixedResOE

logging.disable(logging.INFO)


class MixBi(nn.Module):
    """head "diff": head(post - pre) -> 2 classes. head "water": head(token) -> a water logit
    per date; flood = P(water at post) x P(no water at pre), computed after the crops have
    replaced the coarse water maps of both dates."""

    def __init__(self, lr_ps=16, crop=8, head="diff"):
        super().__init__()
        enc = OlmoEarthEncoder(MODEL_SIZE_TO_ID["tiny"], INP, 16, 64, name="tiny").encoder
        self.mix = MixedResOE(enc, 0, "center", lr_ps, attn="cross_hr")
        self.lr_ps, self.crop, self.kind = lr_ps, crop, head
        self.C = 2 if head == "diff" else 1
        self.head = nn.Linear(enc.embedding_size, self.C * 16 * 16)
        nn.init.zeros_(self.head.weight)
        if head == "water":
            self.head.bias.data[:] = -2.0

    def tok2map(self, d, ps):
        """(..., D) -> (N, 2, ps, ps)."""
        m = self.head(d).view(-1, self.C, 16, 16)
        return F.avg_pool2d(m, 16 // ps) if ps < 16 else m

    def coarse(self, s):
        """Pass 1 -> (s on the GPU, lr, its trace, tokens f, coarse logits m0, water maps)."""
        s = s._replace(**{k: v.cuda(non_blocking=True) for k, v in s._asdict().items()
                          if v is not None})
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr = self.mix.embed(s, self.lr_ps)
            enc = self.mix.lr_trace(lr)
        f = lr.pooled(enc[1]).float()                                      # (B, 2, h, w, D)
        B, _, h, w, _ = f.shape
        P, C = self.lr_ps, self.C

        def grid(m):                        # (B h w, C, P, P) -> (B, C, 64, 64)
            return m.view(B, h, w, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, C, h * P, w * P)

        if self.kind == "water":            # (B, 2 dates, 64, 64) water logits
            wm = torch.stack([grid(self.tok2map(f[:, t].reshape(B * h * w, -1), P))[:, 0]
                              for t in (0, 1)], 1)
            m0 = flood_logits(wm)
        else:
            wm = None
            m0 = grid(self.tok2map((f[:, 1] - f[:, 0]).reshape(B * h * w, -1), P))
        return s, lr, enc, f, m0, wm

    def forward(self, s, sel="entropy", q=0.25, y=None):
        s, lr, enc, f, m0, wm = self.coarse(s)
        if q <= 0:
            self.last_w = wm
            return m0, 0, m0
        cp = self.crop
        with torch.no_grad():
            u = self.scores(sel, s, m0, wm, f, y)
            win = F.avg_pool2d(u[:, None], cp)[:, 0]                        # (B, W, W)
            k = max(1, round(q * win[0].numel()))
            idx = win.flatten(1).topk(k, 1).indices                        # (B, k)
        return self.crops(s, lr, enc, m0, wm, idx, win.shape[-1])

    @torch.no_grad()
    def scores(self, sel, s, m0, wm, f, y=None):
        """The selector's per-pixel score (B, 64, 64); windows take its mean."""
        P = self.lr_ps
        if True:
            lp = m0.float().log_softmax(1)
            u = -(lp.exp() * lp).sum(1)
            if sel == "var" and wm is not None:   # the dates disagree
                u = (wm[:, 1].sigmoid() - wm[:, 0].sigmoid()).float() ** 2
            elif sel == "wunc" and wm is not None:   # each date's own water uncertainty
                pw = wm.float().sigmoid().clamp(1e-6, 1 - 1e-6)
                u = -(pw * pw.log() + (1 - pw) * (1 - pw).log()).sum(1)
            elif sel == "featdiff":
                u = (f[:, 1] - f[:, 0]).norm(dim=-1)
                u = u.repeat_interleave(P, 1).repeat_interleave(P, 2)
                u = u + torch.rand_like(u) * 1e-4
            elif sel == "dbdrop":              # input: post darker than pre (normalized dB)
                x = s.sentinel1.float()                                     # (B, H, W, T, C)
                u = (x[..., 0, :] - x[..., 1, :]).mean(-1)
            elif sel == "random":
                u = torch.rand_like(u)
            elif sel == "oracle":
                u = F.cross_entropy(m0.float(), y.cuda(), ignore_index=-1, reduction="none")
            elif sel == "grid":
                u = (torch.arange(64, device=u.device)[None] // 3 % 2 == 0).float()
                u = (u[..., None] * u[:, None] + torch.rand_like(u[:, :1]) * 1e-3)
        return u

    def crops(self, s, lr, enc, m0, wm, idx, W):
        """Crop the windows idx (B, k) of a W x W window grid on both dates."""
        cp = self.crop
        B, k = idx.shape
        b = torch.arange(B, device=idx.device).repeat_interleave(k)
        py, px = (idx.flatten() // W) * cp, (idx.flatten() % W) * cp
        n = len(b)
        bb, yy, xx = b.repeat(2), py.repeat(2), px.repeat(2)
        tt = torch.cat([torch.zeros(n, dtype=torch.long, device=b.device),
                        torch.ones(n, dtype=torch.long, device=b.device)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hr = self.mix.embed(crop_patches(s, bb, tt, yy, xx, cp, pixels=True), cp,
                                slot=tt, py=yy, px=xx)
            _, (h_x,) = self.mix.tail_multi(lr, [(hr, bb)], enc)
        hr_f = hr.pooled(h_x).float()[:, 0, 0, 0]
        ar = torch.arange(cp, device=b.device)
        r = py[:, None, None] + ar[None, :, None]
        c = px[:, None, None] + ar[None, None, :]
        if wm is not None:                  # crops replace both dates' water, then flood
            wc = wm.clone()
            for t in (0, 1):
                cmt = self.tok2map(hr_f[t * n:(t + 1) * n], cp)[:, 0]          # (n, cp, cp)
                wc[b[:, None, None], t, r, c] = cmt.to(wc.dtype)
            self.last_w = wc
            return flood_logits(wc), n * 2, m0
        cm = self.tok2map(hr_f[n:] - hr_f[:n], cp)                          # (n, 2, cp, cp)
        out = m0.permute(0, 2, 3, 1).clone()
        out[b[:, None, None], r, c] = cm.permute(0, 2, 3, 1).to(out.dtype)
        return out.permute(0, 3, 1, 2), n * 2, m0


def flood_logits(wm):
    """(B, 2, 64, 64) water logits of (pre, post) -> (B, 2, 64, 64) log [1 - p, p] of flood."""
    lp = F.logsigmoid(wm[:, 1].float()) + F.logsigmoid(-wm[:, 0].float())
    return torch.stack([torch.log1p(-lp.exp().clamp(max=1 - 1e-6)), lp], 1)


@torch.no_grad()
def evaluate(net, split, sel, q, n=4000):
    c = Chips(split)
    net.eval()
    io, ioa = IoU(), IoU()
    ids = eval_ids(c, n)
    t, cnt = 0, 0
    for k in range(0, len(ids), 128):
        b = ids[k:k + 128]
        g = np.stack([np.asarray(c.G[i], np.float32) for i in b])
        g = np.where(g != NODATA, g / 100, DB_FLOOR)
        days = np.array([[c.recs[i]["pre"], c.recs[i]["post"]] for i in b])
        y = np.stack([c.label(i) for i in b])
        out, nc, m0 = net(to_sample(g, days, np.ones(days.shape, bool)), sel, q,
                          torch.from_numpy(y))
        io.add(out.argmax(1).cpu().numpy(), y)
        ioa.add(m0.argmax(1).cpu().numpy(), y)
        t, cnt = t + nc, cnt + len(b)
    return round(io.get(), 4), round(ioa.get(), 4), round(t / cnt, 1)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    sel, q, crop = kw.get("sel", "entropy"), float(kw.get("q", .25)), int(kw.get("crop", 8))
    lr_ps, ep = int(kw.get("lr_ps", 16)), int(kw.get("epochs", 6))
    start = int(kw.get("start", 2))          # crops from this epoch (the first: head only)
    tq = float(kw.get("tq", q))
    cfg = Cfg(mode="bi", ps=lr_ps, bs=64)
    head, seed = kw.get("head", "diff"), int(kw.get("seed", 0))
    wl = float(kw.get("wl", 1.0))
    torch.manual_seed(seed)
    net = MixBi(lr_ps, crop, head).cuda()
    dl = DataLoader(WithCodes(Train(Chips("train"), cfg)), batch_size=64, shuffle=True, num_workers=7,
                    collate_fn=collate, drop_last=True, persistent_workers=True, pin_memory=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    w = torch.tensor(CE_W).cuda()
    t0 = time.time()
    for e in range(ep):
        net.mix.encoder.requires_grad_(e >= 1)
        if e == 1:
            for g in opt.param_groups:
                g["lr"] = 1e-4
        net.train()
        ls, n = 0.0, 0
        for s, _, _, _, _, y, _, y3 in dl:
            out, _, m0 = net(s, sel, tq if e >= start else 0.0, y)
            loss = F.cross_entropy(out.float(), y.cuda(), weight=w, ignore_index=-1)
            if head == "water":
                loss = loss + wl * water_loss(net.last_w, torch.tensor([[1, 2]]).expand(len(y), 2), y3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ls, n = ls + loss.item(), n + 1
        print(f"epoch {e + 1}/{ep} loss {ls / n:.4f} {time.time() - t0:.0f}s", flush=True)
    va, va0, nc = evaluate(net, "val", sel, q)
    te, te0, _ = evaluate(net, "test", sel, q)
    import json
    res = dict(name=kw.get("name"), head=head, seed=seed, sel=sel, q=q, crop=crop, lr_ps=lr_ps, val=va, val_lr=va0,
               test=te, test_lr=te0, crops=nc)
    print(json.dumps(res), flush=True)
    if kw.get("ckpt"):
        torch.save(net.state_dict(), kw["ckpt"])
    open("/scratch/timz/mAnyUp/results/geoidchange/mixbi.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
