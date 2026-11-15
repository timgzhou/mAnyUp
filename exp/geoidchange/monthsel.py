"""GEOID GRD series, two stages: find the flood month from a MONTHLY series, then segment around it.

Stage 1 (this script trains it): the monthly series only = per calendar month the acquisition
closest to day 15, among all fetched dates (the fetch's own monthly picks; the extra dates
around the event are never seen). 12 consecutive monthly dates per sample, the flood interval
at a uniform position. Target: interval k = (m[k-1], m[k]] containing GEOID's post, i.e.
m[k] = the first monthly date on or after the post. Scorer: per date, a linear score on
[meanpool f_t, meanpool (f_t - f_{t-1})], softmax over the dates t >= 1 (CE on k).
wl > 0: + a per-date water head (pixel logits) supervised with permanent water on the dates
before event - 14 (balanced water / no-water), and a second selector: excess water
mean_px sigma(w_t) (1 - mean_{s<t} sigma(w_s)).

Stage 2 (stage2=<mixseq checkpoint>, trained teacher-forced on the TRUE interval only, i.e. any
mixseq run): if the picked interval is right, segment at GEOID's post with its pre-event dates
(seqseg protocol, ctx 7); if wrong, at the picked monthly date with the dates before it.
Reports interval hit / top-2, end-to-end IoU, the oracle-interval IoU and tokens per sample.

    GEOIDCHANGE_ROOT=data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366 \\
        python -m exp.geoidchange.monthsel name=x epochs=4 [wl=1] [stage2=ckpt q=0.25 sel=entropy]
"""
import datetime as dt
import hashlib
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

from exp.geoidchange.harness import (BEFORE, INP, NODATA, MODEL_SIZE_TO_ID, OUT, Cfg, Chips, IoU,
                                     OlmoEarthEncoder, eval_ids, to_sample)
from exp.geoidchange.seqseg import sequence
from manyup.inject import MixedResOE

logging.disable(logging.INFO)
NM = int(os.environ.get("MONTHSEL_NM", 7))   # monthly dates per sample: the series spans ~+-6 months,
# so 7 is the longest window with the target at a uniform position 1..6 (12 put it at 5-6 on 85%)
EP = dt.date(1970, 1, 1)
# The model never sees real dates: the fetch's date pattern (mid-month pick nearer day 15 and a
# longer gap at the event month) and the calendar month (season prior) located the flood with
# the images shuffled (2026-11-03). Every sample gets the same fake calendar: a fixed start and
# 30-day steps, i.e. the frame order only. FAKE_DAYS=0 restores the real dates (leaky).
FAKE = os.environ.get("FAKE_DAYS", "1") == "1"
BASE = 18276                # 2020-01-15
STRICT = os.environ.get("MONTHSEL_STRICT", "0") == "1"   # (1: drops 75-85% of chips)


def model_days(days, valid):
    """(B, T) real days -> the days the model sees."""
    if not FAKE:
        return days
    T = days.shape[1]
    return np.broadcast_to(BASE + 30 * np.arange(T), days.shape).copy()


def monthly(c, i):
    """Chip i -> indices (into recs[i]["day"]) of its monthly dates (usable ones), target k."""
    r = c.recs[i]
    best = {}
    for j, x in enumerate(r["day"]):
        d = EP + dt.timedelta(int(x))
        key, s = (d.year, d.month), abs(d.day - 15)
        if key not in best or s < best[key][0]:
            best[key] = (s, j)
    idx = sorted(j for _, j in best.values())
    if STRICT:          # fully valid frames only (target frames had nodata more often: a shortcut;
                        # the model sees no dates, so a dropped month leaves no visible gap)
        off = c.recs[i]["off"]
        idx = np.array([j for j in idx if (np.asarray(c.X[off + j]) != NODATA).all()], dtype=int)
    else:
        idx = c.good(i, idx)
    after = np.nonzero(r["day"][idx] >= r["post"])[0]
    if not len(after) or after[0] == 0:
        return idx, -1
    return idx, int(after[0])


def window(c, i, rng=None):
    """NM consecutive monthly dates holding the target at a uniform position 1..NM-1; None if the
    chip lacks the months for every position (a clamped range would leak the position)."""
    idx, k = monthly(c, i)
    if k < NM - 1 or len(idx) - k < NM - 1:
        return None
    lo, hi = k - NM + 1, k - 1
    if rng is not None:
        s = int(rng.integers(lo, hi + 1))
    else:
        u = int(hashlib.md5(c.recs[i]["chip"].encode()).hexdigest()[:8], 16) / 16 ** 8
        s = lo + int(u * (hi - lo + 1))
    w = idx[s:s + NM]
    return w, k - s


class MonthTrain(Dataset):
    def __init__(self, c, seed=0):
        self.c, self.rng = c, np.random.default_rng(seed)
        self.ids = [i for i in range(len(c.recs)) if window(c, i) is not None]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, n):
        i = self.ids[n]
        w, k = window(self.c, i, self.rng)
        a, _ = self.c.frames(i, w)
        r = self.c.recs[i]
        days = r["day"][w]
        wc = (days < r["event"] - BEFORE).astype(np.int64)        # permanent-water dates
        return a, days, k, wc, np.asarray(self.c.Y[i]).astype(np.int64)


def collate(items):
    B, T = len(items), max(len(it[1]) for it in items)
    x = np.zeros((B, T, 2, 64, 64), np.float32)
    days, valid = np.zeros((B, T), np.int64), np.zeros((B, T), bool)
    wc = np.zeros((B, T), np.int64)
    for b, (a, d, k, c, _) in enumerate(items):
        x[b, :len(d)], days[b, :len(d)], valid[b, :len(d)], wc[b, :len(d)] = a, d, True, c
        days[b, len(d):] = d[-1]
    k = torch.tensor([it[2] for it in items])
    y3 = torch.from_numpy(np.stack([it[4] for it in items]))
    days = model_days(days, valid)
    return to_sample(x, days, valid), torch.from_numpy(days), torch.from_numpy(valid), k, \
        torch.from_numpy(wc), y3


class MonthSel(nn.Module):
    def __init__(self, ps=16, water=False, head="per_date"):
        super().__init__()
        enc = OlmoEarthEncoder(MODEL_SIZE_TO_ID["tiny"], INP, 16, 64, name="tiny").encoder
        self.mix = MixedResOE(enc, 0, "center", ps)
        D, self.ps, self.head = enc.embedding_size, ps, head
        self.score = nn.Linear(2 * D, 1)
        nn.init.zeros_(self.score.weight)
        if head == "joint":     # all NM per-month mean pools concatenated -> NM logits at once
            self.joint = nn.Sequential(nn.LayerNorm(NM * D), nn.Linear(NM * D, 256), nn.GELU(),
                                       nn.Linear(256, NM))
        self.water = nn.Linear(D, ps * ps) if water else None
        if water:
            nn.init.zeros_(self.water.weight)
            self.water.bias.data[:] = -2.0

    def forward(self, s, days, valid):
        s = s._replace(**{k: v.cuda(non_blocking=True) for k, v in s._asdict().items()
                          if v is not None})
        days, valid = days.cuda(), valid.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = self.mix.embed(s, self.ps, times=(days - days[:, :1]).float() / 6)
            x, _ = self.mix.tail_multi(p, [])
        f = p.pooled(x).float()                                         # (B, T, h, w, D)
        prev = torch.cat([f[:, :1], f[:, :-1]], 1)
        if self.head == "joint":
            mp = f.mean((2, 3)) * valid[..., None]
            sc = self.joint(F.pad(mp, (0, 0, 0, NM - mp.shape[1])).flatten(1))[:, :mp.shape[1]]
        else:
            sc = self.score(torch.cat([f.mean((2, 3)), (f - prev).mean((2, 3))], -1))[..., 0]
        ok = valid.clone()
        ok[:, 0] = False                                                # no interval before m[0]
        sc = sc.masked_fill(~ok, -1e4)
        wl = None
        if self.water is not None:
            B, T, h, w, _ = f.shape
            wl = self.water(f).view(B, T, h, w, self.ps, self.ps).permute(0, 1, 2, 4, 3, 5)
            wl = wl.reshape(B, T, h * self.ps, w * self.ps)
        return sc, wl, ok

    @staticmethod
    def excess(wl, valid):
        """Excess water per date: mean_px sigma(w_t) (1 - mean_{s<t} sigma(w_s))."""
        p = torch.sigmoid(wl.float()) * valid[:, :, None, None]
        cs = p.cumsum(1) - p
        n = (valid.float().cumsum(1) - valid.float()).clamp(min=1)[:, :, None, None]
        return (p * (1 - cs / n)).mean((2, 3))


def water_loss(wl, wc, y3):
    """Balanced BCE on the permanent-water dates: water (y3 == 1) vs dry, equal weight."""
    b, t = (wc.cuda() > 0).nonzero(as_tuple=True)
    if not len(b):
        return wl.sum() * 0
    y = y3.cuda()[b]
    ok = y != 255
    tgt = (y == 1).float()
    l = F.binary_cross_entropy_with_logits(wl[b, t].float(), tgt, reduction="none")
    pos, neg = ok & (tgt > 0), ok & (tgt == 0)
    lp = (l * pos).sum() / pos.sum().clamp(min=1)
    ln = (l * neg).sum() / neg.sum().clamp(min=1)
    return 0.5 * (lp + ln) if pos.any() else ln


def wrong_sequence(c, i, j, ctx=7):
    """Segmentation sequence at date index j (not the post): the last ctx + 1 usable dates on or
    before day[j] - 6 within the year before it, then day[j]."""
    r = c.recs[i]
    D = r["day"][j]
    w = c.good(i, np.nonzero((r["day"] > D - 366) & (r["day"] <= D - 6))[0])[-(ctx + 1):]
    idx = list(w) + [j]
    a, _ = c.frames(i, idx)
    return a, r["day"][idx], len(w)


@torch.no_grad()
def evaluate(net, split, n=3000, bs=64, stage2=None, s2kw=None):
    c = Chips(split)
    net.eval()
    items = [(i, *w) for i in eval_ids(c, n) if (w := window(c, i)) is not None]
    rows = []
    for k0 in range(0, len(items), bs):
        part = items[k0:k0 + bs]
        T = max(len(it[1]) for it in part)
        x = np.zeros((len(part), T, 2, 64, 64), np.float32)
        d, v = np.zeros((len(part), T), np.int64), np.zeros((len(part), T), bool)
        for j, (i, w, _) in enumerate(part):
            a, _ = c.frames(i, w)
            dd = c.recs[i]["day"][w]
            x[j, :len(dd)], d[j, :len(dd)], v[j, :len(dd)] = a, dd, True
            d[j, len(dd):] = dd[-1]
        d = model_days(d, v)
        sc, wl, ok = net(to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v))
        top = sc.topk(2, 1).indices.cpu().numpy()
        ex = None
        if wl is not None:
            ex = MonthSel.excess(wl, v_ := torch.from_numpy(v).cuda()).masked_fill(~ok, -1e4)
            ex = ex.argmax(1).cpu().numpy()
        # model-free: biggest drop of mean VV dB since the previous monthly date
        vv = x[:, :, 0].mean((2, 3))
        drop = np.where(v[:, 1:] & v[:, :-1], vv[:, :-1] - vv[:, 1:], -1e9).argmax(1) + 1
        for j, (i, w, k) in enumerate(part):
            rows.append(dict(i=i, w=w, k=k, top=top[j], ex=None if ex is None else ex[j],
                             drop=drop[j], T=int(v[j].sum()),
                             lag=int(c.recs[i]["day"][w[k]] - c.recs[i]["post"])))
    res = {"n": len(rows), "hit": np.mean([r["top"][0] == r["k"] for r in rows]),
           "top2": np.mean([r["k"] in r["top"] for r in rows]),
           "drop_hit": np.mean([r["drop"] == r["k"] for r in rows]),
           "rand_hit": np.mean([1 / max(r["T"] - 1, 1) for r in rows]),
           "lr1_tokens": np.mean([r["T"] for r in rows]) * (64 // net.ps) ** 2}
    for lo, hi in ((0, 7), (8, 14), (15, 21), (22, 999)):         # hit vs post -> m[k] lag
        sel = [r for r in rows if lo <= r["lag"] <= hi]
        res[f"hit_lag{lo}_{hi}"] = np.mean([r["top"][0] == r["k"] for r in sel]) if sel else -1
        res[f"n_lag{lo}_{hi}"] = len(sel)
    if rows[0]["ex"] is not None:
        res["excess_hit"] = np.mean([r["ex"] == r["k"] for r in rows])
    if stage2 is not None:
        res.update(end_to_end(stage2, c, rows, **(s2kw or {})))
    return {k: round(float(v), 4) for k, v in res.items()}


@torch.no_grad()
def end_to_end(net2, c, rows, sel="entropy", q=0.0, bs=64):
    """Stage 2 on the picked interval (e2e) and on the true one (oracle)."""
    from exp.geoidchange.harness import Cfg
    cfg = Cfg(mode="pair", neg_p=0.0, pos="preev", ctx=7, ref="mean", time="days")
    net2.eval()
    out = {}
    for tag in ("oracle", "e2e"):
        io, toks, used = IoU(), 0, 0
        seqs = []
        for r in rows:
            right = tag == "oracle" or r["top"][0] == r["k"]
            s = sequence(c, r["i"], cfg) if right else wrong_sequence(c, r["i"], r["w"][r["top"][0]])
            if s is None:                       # no usable post sequence: count as missed
                s = wrong_sequence(c, r["i"], r["w"][r["top"][0]])
            seqs.append((r["i"], *s))
        for k0 in range(0, len(seqs), bs):
            part = seqs[k0:k0 + bs]
            T = max(len(it[2]) for it in part)
            x = np.zeros((len(part), T, 2, 64, 64), np.float32)
            d, v = np.zeros((len(part), T), np.int64), np.zeros((len(part), T), bool)
            for j, (i, a, dd, _) in enumerate(part):
                x[j, :len(dd)], d[j, :len(dd)], v[j, :len(dd)] = a, dd, True
                d[j, len(dd):] = dd[-1]
            post = torch.tensor([len(it[2]) - 1 for it in part])
            o, _, lt, ct = net2(to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v),
                                post, sel, q)
            io.add(o.argmax(1).cpu().numpy(), np.stack([c.label(i) for i, *_ in part]))
            toks, used = toks + lt + ct, used + len(part)
        out[f"{tag}_iou"], out[f"{tag}_s2_tokens"] = io.get(), toks / used
    return out


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    ep, seed, bs = int(kw.get("epochs", 4)), int(kw.get("seed", 0)), int(kw.get("bs", 32))
    wlw = float(kw.get("wl", 0))
    torch.manual_seed(seed)
    net = MonthSel(16, water=wlw > 0, head=kw.get("head", "per_date")).cuda()
    if kw.get("init"):
        net.load_state_dict(torch.load(kw["init"], map_location="cuda"))
        ep = 0 if kw.get("train", "1") == "0" else ep
    dl = DataLoader(MonthTrain(Chips("train"), seed), batch_size=bs, shuffle=True, num_workers=7,
                    collate_fn=collate, drop_last=True, persistent_workers=True, pin_memory=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    t0 = time.time()
    for e in range(ep):
        net.mix.encoder.requires_grad_(e >= 1)
        if e == 1:
            for g in opt.param_groups:
                g["lr"] = 1e-4
        net.train()
        ls, lw, n = 0.0, 0.0, 0
        for s, days, valid, k, wc, y3 in dl:
            sc, wl, _ = net(s, days, valid)
            loss = F.cross_entropy(sc, k.cuda())
            if wl is not None:
                l2 = water_loss(wl, wc, y3)
                loss, lw = loss + wlw * l2, lw + l2.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ls, n = ls + loss.item(), n + 1
        print(f"[{kw.get('name')}] epoch {e + 1}/{ep} loss {ls / max(n, 1):.4f} water "
              f"{lw / max(n, 1):.4f} {time.time() - t0:.0f}s", flush=True)
    if kw.get("save"):
        os.makedirs(os.path.dirname(kw["save"]) or ".", exist_ok=True)
        torch.save(net.state_dict(), kw["save"])
    net2, s2kw = None, None
    if kw.get("stage2"):
        from exp.geoidchange.mixseq import MixSeq
        net2 = MixSeq(int(kw.get("lr_ps", 16)), int(kw.get("crop", 8))).cuda()
        net2.load_state_dict(torch.load(kw["stage2"], map_location="cuda"))
        s2kw = {"sel": kw.get("sel", "entropy"), "q": float(kw.get("q", 0))}
    res = {"name": kw.get("name"), "seed": seed, "epochs": ep, "wl": wlw, "fake_days": FAKE, "nm": NM, "strict": STRICT, "head": kw.get("head", "per_date"),
           "stage2": kw.get("stage2", ""), **(s2kw or {})}
    for split in kw.get("splits", "val,test").split(","):
        res[split] = evaluate(net, split, int(kw.get("eval_n", 3000)), stage2=net2, s2kw=s2kw)
        print(split, json.dumps(res[split]), flush=True)
    open(f"{OUT}/monthsel.jsonl", "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
