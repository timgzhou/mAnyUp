"""Temporal MiSTR on 512 px same-scene GEOID tiles: FIND THE EVENT in a same-orbit S1 RTC series.

Data (exp.geoidchange.tileseries_cache): per 512 px quadrant, consecutive passes of the relative
orbit of GEOID's post scene (the scene CEMS delineated on); label = the CEMS flood at that post
pass (tilecache .y.npy). A sample is a window of T consecutive passes holding the post pass at a
UNIFORM position k in 1..T-1 (train: random, eval: fixed per record), on a FAKE regular calendar
(pass i -> day BASE + 12 i): neither position nor timing tells where the event is.

Model (exp.geoidchange.mixseq.MixSeq parts): coarse pass at lr_ps on all T passes; per pass t >= 1
a flood map m_t = head(f_t - mean_{s < t} f_s) (causal reference). Temporal selection, no
attention: t* = argmax_t mean flood probability of m_t (tsel=score; random / oracle). Spatial:
the entropy (or random) windows of m_{t*}; a crop token at t* and at the nref passes before it in
each window, crop map = head(crop_t* - mean crop refs) replacing m_{t*} there. Output = the map at t*.
Train: per-pass coarse CE (post pass: the label; passes before it: no flood; after it: no NEW
flood when after=zero, ignored when after=ignore) + CE of the crop-refined map at the TRUE post
pass (teacher forcing: crops are learnt only at the right time).
Eval: hit (t* = post), hit within one pass, end-to-end IoU (map at t* vs the label), oracle IoU
(t* = post), random-date IoU, coarse-only IoU at t*, tokens per sample; + VV-drop heuristic hit.

    python -m exp.geoidchange.tileseq name=x lr_ps=64 q=0 epochs=20      -> results/geoidchange/tileseq.jsonl
"""
import json
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from exp.geoidchange.harness import OUT, IoU, to_sample
from exp.geoidchange.mixseq import MixSeq
from manyup.encoders.olmoearth import _spatial_size, crop_patches

logging.disable(logging.INFO)
ROOT = os.environ.get("GEOIDTSER_ROOT", "data/GEOID-Flood-tileseries/cache")
LAB = "data/GEOID-Flood-tiles512-samescene"
S = 512
NODATA = -32768
DB_FLOOR = -50.0
BASE = 18276


class Series(Dataset):
    def __init__(self, split, T=8, augment=False, n=0, gap=0, root=None):
        root = root or ROOT
        recs = json.load(open(f"{root}/{split}.json"))
        for r in recs:                                                         # gap > 0: thin to passes
            r["idx"], r["pp"], r["rday"] = self.thin(r, gap)                   # >= gap days apart
        self.recs = [r for r in recs if len(r["idx"]) >= T and self.positions(r, T)]
        self.dropped = len(recs) - len(self.recs)
        if n:
            self.recs = self.recs[:n]
        self.X = np.memmap(f"{root}/{split}.x", dtype=np.int16, mode="r").reshape(-1, 2, S, S)
        self.Y = np.load(f"{LAB}/{split}.y.npy", mmap_mode="r")
        self.T, self.augment = T, augment

    @staticmethod
    def thin(r, gap):
        """Stored pass indices kept, the post's position among them, real days from post. Greedy outward
        from the post pass: keep a pass when it is >= gap days from the last kept one (gap 0 = all)."""
        t = [datetime.fromisoformat(x).timestamp() / 86400 for x in r["time"]]
        p = r["post"]
        b, a = [p], [p]
        for i in range(p - 1, -1, -1):
            if t[b[-1]] - t[i] >= gap:
                b.append(i)
        for i in range(p + 1, len(t)):
            if t[i] - t[a[-1]] >= gap:
                a.append(i)
        idx = b[::-1] + a[1:]
        return idx, len(b) - 1, [round(t[i] - t[p], 2) for i in idx]

    @staticmethod
    def positions(r, T):
        A = len(r["idx"])
        lo, hi = max(1, r["pp"] - (A - T)), min(T - 1, r["pp"])
        return list(range(lo, hi + 1))

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        pos = self.positions(r, self.T)
        if "k_fix" in r:                                                       # eval at a set position
            k = r["k_fix"]
        elif getattr(self, "k_post", None):                                     # viz: post at a set position
            k = min(pos, key=lambda p: abs(p - self.k_post))
        else:
            k = pos[np.random.randint(len(pos))] if self.augment else \
                pos[np.random.default_rng(r["rec"]).integers(len(pos))]
        s0 = r["pp"] - k
        a = np.asarray(self.X[r["off"] + np.asarray(r["idx"][s0:s0 + self.T])])   # (T, 2, S, S)
        rday = np.asarray(r["rday"][s0:s0 + self.T], dtype=np.float32)           # real days from post
        x = a.astype(np.float32) / 100
        ok = a != NODATA
        one = ok.any(1, keepdims=True) & ~ok                                   # one band missing
        x[one] = DB_FLOOR
        ok = ok | one
        valid = ok.mean((1, 2, 3)) > 0.05
        for t in range(self.T):
            for b in range(2):
                bad = ~ok[t, b]
                if bad.any():
                    x[t, b][bad] = np.median(x[t, b][~bad]) if (~bad).any() else DB_FLOOR
        yl = np.asarray(self.Y[r["rec"]])
        if getattr(self, "y3", False):            # 0 dry, 1 permanent water, 2 flood, -1 unlabelled
            y = yl.astype(np.int64)
        else:
            y = (yl == 2).astype(np.int64)
        y[yl == 255] = -1
        if self.augment:
            kk = np.random.randint(4)
            x, y = np.rot90(x, kk, (2, 3)), np.rot90(y, kk, (0, 1))
            if np.random.rand() < 0.5:
                x, y = x[..., ::-1], y[..., ::-1]
            x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        days = BASE + 12 * np.arange(self.T, dtype=np.int64)
        return x, days, valid, k, y, rday


def collate(items):
    x = np.stack([it[0] for it in items])
    d = np.stack([it[1] for it in items])
    v = np.stack([it[2] for it in items])
    return (to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v),
            torch.tensor([it[3] for it in items]), torch.from_numpy(np.stack([it[4] for it in items])),
            torch.from_numpy(x[:, :, 0].mean((2, 3))),                        # mean VV per pass
            torch.from_numpy(np.stack([it[5] for it in items])))               # real days from post


def vv_drop_pick(vv, valid):
    """Heuristic, no model: the pass whose mean VV falls most below the mean of the passes
    before it. vv (B, T) mean dB."""
    B, T = vv.shape
    v = valid.float()
    ref = torch.cumsum(vv * v, 1)[:, :-1] / torch.cumsum(v, 1)[:, :-1].clamp(min=1)
    drop = ref - vv[:, 1:]
    drop[~valid[:, 1:]] = -1e9
    return drop.argmax(1) + 1


class EventSeq(MixSeq):
    def forward(self, s, days, valid, post, tsel="score", q=0.25, sel="entropy", nref=2):
        s = s._replace(**{k: v.cuda(non_blocking=True) for k, v in s._asdict().items()
                          if v is not None})
        days, valid, post = days.cuda(), valid.cuda(), post.cuda()
        rel = (days - days[:, :1]).float() / 6
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr = self.mix.embed(s, self.lr_ps, times=rel)
            enc = self.mix.lr_trace(lr)
        f = lr.pooled(enc[1]).float()                                          # (B, T, h, w, D)
        B, T, h, w, D = f.shape
        P = self.lr_ps
        bi = torch.arange(B, device=f.device)
        v = valid.float()[:, :, None, None, None]
        ref = torch.cumsum(f * v, 1)[:, :-1] / torch.cumsum(v, 1)[:, :-1].clamp(min=1)   # mean_{s<t}
        E = getattr(self, "ref_n", 3)
        early = getattr(self, "ref_mode", "causal") == "early"
        if early:       # baseline reference: mean of passes s < min(t, E) (an early flood stays out)
            j = (torch.arange(1, T, device=f.device).clamp(max=E) - 1)
            ref = ref[:, j]
        d = self.feat(f[:, 1:], ref)
        m = self.tok2map(d.reshape(-1, d.shape[-1]), P)
        m = m.view(B, T - 1, h, w, 2, P, P).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T - 1, 2, h * P, w * P)
        H = _spatial_size(s)
        lo = (h * P - H) // 2
        if h * P != H:
            m = m[..., lo:lo + H, lo:lo + H]
        lr_tokens = int(valid.sum()) * h * w
        with torch.no_grad():
            score = m.float().softmax(2)[:, :, 1].mean((2, 3))                 # (B, T - 1)
            if getattr(self, "tscore", "max") == "rise":   # onset: largest jump over the previous pass
                prev = torch.cat([torch.zeros_like(score[:, :1]), score[:, :-1]], 1)
                pv = torch.cat([torch.ones_like(valid[:, :1]), valid[:, 1:-1]], 1)
                score = torch.where(pv, score - prev, score)
            score[~valid[:, 1:]] = -1.0
            if tsel == "oracle":
                ts = post
            elif tsel == "near":        # training: the pick when within one pass of post, else post
                pick = score.argmax(1) + 1
                ts = torch.where((pick - post).abs() <= 1, pick, post)
            elif tsel == "random":
                ts = torch.multinomial(valid[:, 1:].float() + 1e-6, 1)[:, 0] + 1
            else:
                ts = score.argmax(1) + 1
        m0 = m[bi, ts - 1]
        if q <= 0:
            return m0, m0, m, ts, lr_tokens, 0
        cp = self.crop
        with torch.no_grad():
            lp = m0.float().log_softmax(1)
            u = -(lp.exp() * lp).sum(1) if sel == "entropy" else torch.rand_like(m0[:, 0].float())
            win = F.avg_pool2d(u[:, None], cp)[:, 0]
            W = win.shape[-1]
            k = max(1, round(q * W * W))
            idx = win.flatten(1).topk(k, 1).indices
        wb = bi.repeat_interleave(k)
        wy, wx = (idx.flatten() // W) * cp, (idx.flatten() % W) * cp
        nwin = len(wb)
        if early:       # crop references = the same early passes (those before t*)
            refs = torch.arange(E, device=f.device)[None].expand(B, E)
            dts = torch.cat([ts[:, None], refs], 1)
            okd = torch.cat([torch.ones_like(ts[:, None], dtype=torch.bool), refs < ts[:, None]], 1)
        else:
            dts = ts[:, None] - torch.arange(nref + 1, device=f.device)[None]  # (B, 1 + nref): t*, refs
            okd = dts >= 0
        okd = okd & valid.gather(1, dts.clamp(min=0))
        okd[:, 0] = True
        ci, cj = okd[wb].nonzero(as_tuple=True)
        ct = dts[wb][ci, cj]
        bb, yy, xx = wb[ci], wy[ci], wx[ci]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hr = self.mix.embed(crop_patches(s, bb, ct, yy, xx, cp, pixels=True), cp,
                                slot=rel[bb, ct], py=yy + lo, px=xx + lo)
            _, (hx,) = self.mix.tail_multi(lr, [(hr, bb)], enc)
        hf = hr.pooled(hx).float()[:, 0, 0, 0]
        is_post = cj == 0
        z = torch.zeros(nwin, D, device=hf.device)
        pre_sum = z.index_add(0, ci[~is_post], hf[~is_post])
        pre_n = torch.zeros(nwin, device=hf.device).index_add_(
            0, ci[~is_post], torch.ones_like(ci[~is_post], dtype=torch.float))
        post_f = z.index_add(0, ci[is_post], hf[is_post])
        cm = self.tok2map(self.feat(post_f, pre_sum / pre_n.clamp(min=1)[:, None]), cp)
        ar = torch.arange(cp, device=f.device)
        r = wy[:, None, None] + ar[None, :, None]
        c = wx[:, None, None] + ar[None, None, :]
        out = m0.permute(0, 2, 3, 1).clone()
        out[wb[:, None, None], r, c] = cm.permute(0, 2, 3, 1).to(out.dtype)
        return out.permute(0, 3, 1, 2), m0, m, ts, lr_tokens, len(ci)


def per_pass_targets(y, post, T, after, near=0):
    """(B, H, W) label, (B,) post position -> (B, T - 1, H, W) targets for passes 1..T-1."""
    B = len(y)
    t = torch.arange(1, T, device=y.device)[None, :, None, None]
    p = post[:, None, None, None]
    yt = torch.where(y[:, None] >= 0, 0, -1).expand(B, T - 1, *y.shape[1:]).clone()
    yt = torch.where(t == p, y[:, None], yt)
    if after == "ignore":
        yt = torch.where(t > p, -1, yt)
    if near:            # passes next to post: the flood may already / still show -> no target
        yt = torch.where((t != p) & ((t - p).abs() <= near), -1, yt)
    return yt


@torch.no_grad()
def evaluate(net, ds, sel, q, nref, bs=8):
    net.eval()
    res = {}
    dl = DataLoader(ds, batch_size=bs, num_workers=6, collate_fn=collate)
    acc = {m: dict(io=IoU(), io0=IoU(), hit=0, hit1=0, hitd=0) for m in ("score", "oracle", "random")}
    vvhit, n, lt, ct = 0, 0, 0, 0
    for s, d, v, post, y, vv, rd in dl:
        yn = y.numpy()
        for mode in acc:
            out, m0, _, ts, a, b = net(s, d, v, post, mode, q, sel, nref)
            A = acc[mode]
            A["io"].add(out.argmax(1).cpu().numpy(), yn)
            A["io0"].add(m0.argmax(1).cpu().numpy(), yn)
            A["hit"] += int((ts.cpu() == post).sum())
            A["hit1"] += int(((ts.cpu() - post).abs() <= 1).sum())
            A["hitd"] += int((rd.gather(1, ts.cpu().long()[:, None]).abs() <= 13).sum())   # pick within 13 d
            if mode == "score":
                lt, ct = lt + a, ct + b
        vvhit += int((vv_drop_pick(vv, v) == post).sum())
        n += len(y)
    for mode, A in acc.items():
        tag = "" if mode == "score" else f"_{mode}"
        res[f"iou{tag}"] = round(A["io"].get(), 4)
        res[f"iou_lr{tag}"] = round(A["io0"].get(), 4)
        if mode != "oracle":
            res[f"hit{tag}"] = round(A["hit"] / n, 4)
            res[f"hit1{tag}"] = round(A["hit1"] / n, 4)
            res[f"hit13d{tag}"] = round(A["hitd"] / n, 4)
    res.update(hit_vvdrop=round(vvhit / n, 4), lr_tokens=round(lt / n, 1), crop_tokens=round(ct / n, 1), n=n)
    return res


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    sel, q, crop = kw.get("sel", "entropy"), float(kw.get("q", 0)), int(kw.get("crop", 32))
    lr_ps, ep, seed = int(kw.get("lr_ps", 64)), int(kw.get("epochs", 20)), int(kw.get("seed", 0))
    bs, T, nref = int(kw.get("bs", 8)), int(kw.get("T", 8)), int(kw.get("nref", 2))
    ev_every, init, after = int(kw.get("eval_every", 2)), kw.get("init", ""), kw.get("after", "zero")
    cw = float(kw.get("coarse_w", 1))
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = EventSeq(lr_ps, crop, "diff").cuda()
    net.ref_mode, net.ref_n = kw.get("ref", "causal"), int(kw.get("ref_n", 3))
    net.tscore = kw.get("tscore", "max")
    near, ttsel = int(kw.get("near", 0)), kw.get("train_tsel", "oracle")
    if init:
        net.load_state_dict(torch.load(init, map_location="cuda"))
    n_small = int(kw.get("n", 0))
    gap = float(kw.get("gap", 0))
    tr = Series("train", T, augment=True, n=n_small, gap=gap)
    va, te = Series(kw.get("val_split", "val"), T, n=n_small, gap=gap), Series("test", T, n=n_small, gap=gap)
    print(f"[{kw.get('name')}] train {len(tr)} (dropped {tr.dropped}) val {len(va)} test {len(te)}", flush=True)
    yy = np.stack([np.asarray(tr.Y[r["rec"]])[::8, ::8] for r in tr.recs[::3]])
    p1 = float((yy == 2).sum() / max((yy != 255).sum(), 1))
    w = torch.tensor([2 * p1, 2 * (1 - p1)]).float().cuda()
    dl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=7, collate_fn=collate,
                    drop_last=True, persistent_workers=True, pin_memory=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4 if init else 1e-3)
    best, curve, t0 = (-1.0, 0, None), [], time.time()
    max_min = float(kw.get("max_min", 140))       # wall clock: stop training, still eval + save
    for e in range(ep):
        if (time.time() - t0) / 60 > max_min:
            print(f"[{kw.get('name')}] max_min reached after {e} epochs", flush=True)
            break
        net.mix.encoder.requires_grad_(e >= 1 or bool(init))
        if e == 1 and not init:
            for g in opt.param_groups:
                g["lr"] = 1e-4
        net.train()
        ls, nb = 0.0, 0
        for s, d, v, post, y, _, _ in dl:
            out, m0, m, _, _, _ = net(s, d, v, post, ttsel, q, sel, nref)
            y, pc = y.cuda(), post.cuda()
            yt = per_pass_targets(y, pc, T, after, near)
            loss = cw * F.cross_entropy(m.flatten(0, 1).float(), yt.flatten(0, 1), weight=w, ignore_index=-1)
            if out is not m0:
                loss = loss + F.cross_entropy(out.float(), y, weight=w, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ls, nb = ls + loss.item(), nb + 1
        msg = ""
        if ev_every and ((e + 1) % ev_every == 0 or e + 1 == ep):
            r = evaluate(net, va, sel, q, nref)
            curve.append((e + 1, r["iou"], r["hit"]))
            msg = f" val e2e {r['iou']:.4f} hit {r['hit']:.3f} oracle {r['iou_oracle']:.4f}"
            if r["iou"] > best[0]:
                best = (r["iou"], e + 1, {k: t.detach().clone() for k, t in net.state_dict().items()})
        print(f"[{kw.get('name')}] epoch {e + 1}/{ep} loss {ls / max(nb, 1):.4f}{msg} {time.time() - t0:.0f}s",
              flush=True)
    if best[2] is not None:
        net.load_state_dict(best[2])
    if kw.get("save"):
        os.makedirs(os.path.dirname(kw["save"]) or ".", exist_ok=True)
        torch.save(net.state_dict(), kw["save"])
    res = {"name": kw.get("name"), "sel": sel, "q": q, "crop": crop, "lr_ps": lr_ps, "seed": seed,
           "epochs": ep, "T": T, "nref": nref, "after": after, "ref": net.ref_mode, "ref_n": net.ref_n,
           "near": near, "train_tsel": ttsel, "tscore": net.tscore, "gap": gap, "init": init, "best_epoch": best[1],
           "curve": curve}
    for split, ds in (("val", va), ("test", te)):
        res[split] = evaluate(net, ds, sel, q, nref)
    print(json.dumps(res), flush=True)
    open(f"{OUT}/tileseq.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
