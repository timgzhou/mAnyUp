"""Full-history, time-causal FireViT for DailyWildfireCAN (GEOID-tracking style).

Instead of the authors' fixed 3-day window, every prediction sees ALL earlier fire days of its tile
(up to --K days), and attention is causal in time: tokens of day t attend only to days <= t. One
forward over a sequence predicts next-day new burn after EVERY day (many outputs per sequence).

Days: the tile-days of a split (inputs + targets of its 3-day samples, i.e. the store's days for
that split's fires), per (tile, year), sorted by day of burn. Days can skip calendar days (no
activity in the tile); the time code is the day offset to the last day of the sequence.
Step t's target = pixels burned on calendar day dob_t + 1 and not burned by day t (authors' label,
1-px holes filled); steps whose next calendar day is not in the split are not supervised.

  train  windows of <= K consecutive split days per (tile, year), stride K // 2, loss on every
         supervised step
  eval   EXACTLY the authors' 3-day samples (same target pixels, same AUC-PR): sequence = every split
         day of the tile up to the sample's last input day (the 3 input days included), last K days;
         the prediction after the last day is scored. Comparable to the 3-day numbers.

    python -m exp.wildfire.seq --patch 16 --head mask --K 16 --name seq_p16_mask_K16
"""
import argparse
import warnings
import csv
import io
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage import morphology
from torch import nn
from torch.utils.data import DataLoader, Dataset

from exp.bench.flop_trace import count_macs
from exp.wildfire import data as D
from exp.wildfire import store as S
from exp.wildfire.train import auc, loss_fn, BinaryPrecisionRecallCurve, BinaryPrecision, BinaryRecall
from exp.wildfire.vit import Block, FireViT

warnings.filterwarnings("ignore", category=FutureWarning)
CKPT = Path("checkpoints/wildfire")
RESULTS = Path("results/wildfire/seq.csv")


# ----------------------------------------------------------------------------- data
def split_days(split, inputs=True):
    """(tile, year) -> sorted tile-days (dob) of the split: input days of its 3-day samples (the store
    keeps input channels only for these), or with inputs=False also the target-only days."""
    g = defaultdict(set)
    for s in json.load(open(D.ROOT / f"index_T3_{split}.json")):
        for k in range(len(s["seq"]) + (0 if inputs else 1)):
            g[(s["tile"], s["year"])].add(s["dob"] + k)
    return {k: sorted(v) for k, v in g.items()}


def train_windows(split, K):
    out, tgt = [], split_days(split, inputs=False)
    for (tile, year), days in split_days(split).items():
        last, nxt = len(days), tgt[(tile, year)]
        for st in range(0, max(last - 1, 1), max(K // 2, 1)):
            w = days[st:st + K]
            if any(d + 1 in set(nxt) for d in w):
                out.append(dict(tile=tile, year=year, days=w, all=nxt))
            if st + K >= last:
                break
    return out


def eval_items(split, K):
    days = split_days(split)
    out = []
    for s in json.load(open(D.ROOT / f"index_T3_{split}.json")):
        end = s["dob"] + len(s["seq"]) - 1
        h = [d for d in days[(s["tile"], s["year"])] if d <= end][-K:]
        out.append(dict(tile=s["tile"], year=s["year"], days=h, all=[end + 1], score_last=True))
    return out


_STATIC = {}


def load_raw(tile, year, dob):
    return np.unpackbits(np.load(S._day_path(tile, year, dob))["raw"]).reshape(256, 256) > 0


def load_day(tile, year, dob):
    d = np.load(S._day_path(tile, year, dob))
    fid = str(d["static"])
    key = (tile, fid)
    if key not in _STATIC:
        if len(_STATIC) > 256:
            _STATIC.clear()
        _STATIC[key] = np.load(S._static_path(tile, fid))["x"]
    x = np.empty((D.N_CHANNELS, 256, 256), np.float16)
    x[:D.N_DYNAMIC] = d["dyn"]
    x[D.N_DYNAMIC:D.N_DYNAMIC + 34] = _STATIC[key]
    x[-2] = np.unpackbits(d["burned"]).reshape(256, 256)
    x[-1] = d["arrival"]
    raw = np.unpackbits(d["raw"]).reshape(256, 256) > 0
    return x, raw


class SeqDS(Dataset):
    """-> x (L, 50, 256, 256) fp16, y (L, 256, 256) uint8, sup (L,) bool, t (L,) day offset to last day."""
    def __init__(self, items, min_hist=1):
        self.items, self.min_hist = items, min_hist     # train: supervise step j only if it has >= min_hist days

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        days, nxt = it["days"], set(it["all"])
        L = len(days)
        x = np.empty((L, D.N_CHANNELS, 256, 256), np.float16)
        for j, d in enumerate(days):
            x[j], _ = load_day(it["tile"], it["year"], d)
        y = np.zeros((L, 256, 256), np.uint8)
        sup = np.zeros(L, bool)
        for j, d in enumerate(days):
            if it.get("score_last") and j != L - 1:
                continue
            if j < self.min_hist - 1:
                continue
            if d + 1 in nxt:
                raw = load_raw(it["tile"], it["year"], d + 1)
                lab = raw & ~(x[j, -2] > 0)
                y[j] = morphology.remove_small_holes(lab, area_threshold=1)   # as store.load / the authors
                sup[j] = True
        t = np.array(days, np.float32) - days[-1]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(sup), torch.from_numpy(t)


def collate(batch):
    """Left-pad to the longest sequence (pad steps: valid = False)."""
    L = max(b[0].shape[0] for b in batch)
    B = len(batch)
    x = torch.zeros(B, L, D.N_CHANNELS, 256, 256, dtype=torch.float16)
    y = torch.zeros(B, L, 256, 256, dtype=torch.uint8)
    sup = torch.zeros(B, L, dtype=torch.bool)
    valid = torch.zeros(B, L, dtype=torch.bool)
    t = torch.zeros(B, L)
    for i, (xi, yi, si, ti) in enumerate(batch):
        n = xi.shape[0]
        x[i, L - n:], y[i, L - n:], sup[i, L - n:], t[i, L - n:], valid[i, L - n:] = xi, yi, si, ti, True
    return x, y, sup, valid, t


# ----------------------------------------------------------------------------- model
def time_code(t, dim):
    """Sinusoidal code of the (non-positive) day offset t (B, L) -> (B, L, dim)."""
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


class CausalBlock(Block):
    def forward(self, x, mask):
        B, N, Dm = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, Dm // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, N, Dm)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


class FireSeqViT(FireViT):
    """FireViT with any number of days, causal attention in time, a prediction after every day."""
    def __init__(self, patch=16, dim=192, depth=12, heads=3, head="mask"):
        super().__init__(patch, dim, depth, heads, T=1, head=head)
        self.blocks = nn.ModuleList(CausalBlock(dim, heads) for _ in range(depth))
        self.tproj = nn.Linear(dim, dim)
        del self.step
        self.apply(self._init)
        if head == "mask":
            nn.init.zeros_(self.fire[-1].weight); nn.init.zeros_(self.fire[-1].bias)

    def forward(self, x, valid, t):              # x (B, L, C, H, W) -> logits (B, L, H, W)
        B, L = x.shape[:2]
        N = self.g * self.g
        tok = self.embed(x.flatten(0, 1)).flatten(2).transpose(1, 2).view(B, L, N, -1)
        tok = tok + self.pos + self.tproj(time_code(t, tok.shape[-1]).to(tok.dtype))[:, :, None]
        step = torch.arange(L, device=x.device)
        causal = step[:, None] >= step[None, :]                                   # (L, L) query day >= key day
        m = causal[None] & valid[:, None, :]                                       # (B, L, L)
        m = m | torch.eye(L, dtype=torch.bool, device=x.device)[None]              # pad queries see themselves
        mask = m.repeat_interleave(N, 1).repeat_interleave(N, 2)[:, None]          # (B, 1, LN, LN)
        z = tok.flatten(1, 2)
        for b in self.blocks:
            z = b(z, mask)
        z = self.norm(z).view(B, L, N, -1)
        fs = self._fire_state(x)                                                   # (B, L, 3, H, W)
        if self.head_kind == "conv":
            f = self.proj(z.flatten(0, 1).transpose(1, 2).reshape(B * L, -1, self.g, self.g))
            f = F.interpolate(f, scale_factor=self.p, mode="bilinear", align_corners=False)
            out = self.dec(torch.cat([f, fs.flatten(0, 1).to(f.dtype)], 1))
        else:
            out = self.head(z.flatten(0, 1)).transpose(1, 2).reshape(B * L, self.p * self.p, self.g, self.g)
            out = F.pixel_shuffle(out, self.p)
            if self.head_kind == "mask":
                out = out + self.fire(fs.flatten(0, 1).to(out.dtype))
        return out.view(B, L, *out.shape[-2:])

    @staticmethod
    def _fire_state(x):
        b = x[:, :, -2:]
        prev = torch.cat([torch.zeros_like(b[:, :1, :1]), b[:, :-1, :1]], 1)
        return torch.cat([b, b[:, :, :1] - prev], 2)


# ----------------------------------------------------------------------------- train / eval
def loss_steps(logits, y):
    """loss_fn with the dice term per step (averaged over steps) instead of pooled over every step of
    the batch: (S, H, W) supervised steps. Focal = per-pixel mean, as loss_fn."""
    y = y.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    pt = torch.exp(-bce)
    focal = (torch.where(y == 1, 0.85, 0.15) * (1 - pt) ** 2 * bce).mean()
    p = torch.sigmoid(logits).flatten(1)
    yy = y.flatten(1)
    dice = 1 - (2 * (p * yy).sum(1) + 1.0) / (p.sum(1) + yy.sum(1) + 1.0)
    return 0.5 * focal + 0.5 * dice.mean()



@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    curve = BinaryPrecisionRecallCurve(thresholds=200).to(dev)
    prec, rec = BinaryPrecision().to(dev), BinaryRecall().to(dev)
    tot, n = 0.0, 0
    for x, y, sup, valid, t in loader:
        x, y, valid, t = x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True), valid.to(dev), t.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, valid, t)[:, -1].float()                             # after the last day
        y = y[:, -1]
        tot += loss_fn(logits, y).item(); n += 1
        pr = torch.sigmoid(logits)
        curve.update(pr, y.long()); prec.update((pr > 0.5).long(), y.long()); rec.update((pr > 0.5).long(), y.long())
    P, R, _ = curve.compute()
    return dict(loss=tot / max(n, 1), aucpr=float(auc(R.cpu().numpy(), np.nan_to_num(P.cpu().numpy(), nan=1.0))),
                precision=prec.compute().item(), recall=rec.compute().item())


def gmacs(model, dev, L):
    """Cost of one forward over L days (all L predictions)."""
    x = torch.zeros(1, L, D.N_CHANNELS, 256, 256, device=dev)
    valid, t = torch.ones(1, L, dtype=torch.bool, device=dev), -torch.arange(L - 1, -1, -1., device=dev)[None]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), count_macs() as c:
        model(x, valid, t)
    return c.total / 1e9


def append_rows(rows, header):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    lock = RESULTS.with_suffix(".lock")
    for _ in range(600):
        try:
            lock.mkdir(); break
        except FileExistsError:
            time.sleep(1)
    else:
        raise RuntimeError(f"stale lock {lock}")
    try:
        old = RESULTS.read_text() if RESULTS.exists() else ",".join(header) + "\n"
        buf = io.StringIO(); csv.writer(buf, lineterminator="\n").writerows(rows)
        tmp = RESULTS.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(old + buf.getvalue()); os.replace(tmp, RESULTS)
    finally:
        lock.rmdir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--head", default="mask", choices=["linear", "mask", "conv"])
    ap.add_argument("--K", type=int, default=16, help="max days per sequence (train window and eval history)")
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_hours", type=float, default=2.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--min_hist", type=int, default=1, help="train: supervise only steps with >= this many days")
    ap.add_argument("--loss", default="pool", choices=["pool", "step"], help="dice pooled over steps / per step")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    name = a.name or f"seq_p{a.patch}_{a.head}_K{a.K}_lr{a.lr:g}_s{a.seed}"
    if not a.smoke and RESULTS.exists() and any(l.startswith(name + ",") for l in open(RESULTS)):
        print("done:", name, "already in", RESULTS); return
    torch.manual_seed(a.seed)
    dev = "cuda"
    t0 = time.time()
    model = FireSeqViT(a.patch, a.dim, a.depth, a.heads, head=a.head).to(dev)
    tr_items = train_windows("train", a.K)
    if a.smoke:
        tr_items = tr_items[:40]
    sup_steps = sum(sum(d + 1 in set(w["all"]) for d in w["days"]) for w in tr_items)
    print(f"{name}: {len(tr_items)} train windows, {sup_steps} supervised steps "
          f"(3-day protocol: 36,696 per epoch)", flush=True)
    mk = lambda items, bs, sh: DataLoader(SeqDS(items, a.min_hist if sh else 1), batch_size=bs, shuffle=sh, num_workers=a.workers,
                                          collate_fn=collate, pin_memory=True, persistent_workers=True, drop_last=sh)
    train = mk(tr_items, a.bs, True)
    val_items = eval_items("val", a.K)
    val = mk(val_items[:64] if a.smoke else val_items, a.eval_bs, False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(train), len(train)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps - warm, 1))], milestones=[warm])
    CKPT.mkdir(parents=True, exist_ok=True)
    last, best, best_auc = CKPT / f"{name}_last.pt", CKPT / f"{name}_best.pt", CKPT / f"{name}_bestauc.pt"
    ep0, best_val, log = 0, math.inf, []
    lossf = loss_steps if a.loss == "step" else loss_fn
    if last.exists() and not a.smoke:
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ep0, best_val, log = ck["epoch"], ck["best_val"], ck["log"]
        print(f"resume at epoch {ep0}, best val loss {best_val:.4f}", flush=True)
    for ep in range(ep0, 1 if a.smoke else a.epochs):
        model.train(); te, tl = time.time(), 0.0
        for i, (x, y, sup, valid, t) in enumerate(train):
            x, y, sup, valid, t = (x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True),
                                   sup.to(dev), valid.to(dev), t.to(dev))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, valid, t).float()
            m = sup & valid
            if not m.any():
                continue
            loss = lossf(logits[m], y[m])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item()
            if a.smoke and i % 5 == 0:
                print(f"  step {i} loss {loss.item():.4f} L {x.shape[1]} mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB "
                      f"{time.time() - te:.0f}s", flush=True)
        v = evaluate(model, val, dev)
        log.append(dict(epoch=ep + 1, train_loss=tl / len(train), **{f"val_{k}": x for k, x in v.items()}))
        print(f"epoch {ep + 1}/{a.epochs} train {tl / len(train):.4f} val loss {v['loss']:.4f} "
              f"aucpr {v['aucpr']:.4f} | {(time.time() - te) / 60:.1f} min", flush=True)
        if a.smoke:
            print("peak mem", torch.cuda.max_memory_allocated() / 1e9, "GB"); return
        if v["loss"] < best_val:
            best_val = v["loss"]; torch.save(model.state_dict(), best)
        if v["aucpr"] >= max(r["val_aucpr"] for r in log):
            torch.save(model.state_dict(), best_auc)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, best_val=best_val, log=log), last)
        el = time.time() - t0
        if ep + 1 < a.epochs and el + el / (ep + 1 - ep0) > a.max_hours * 3600:
            print("time budget: stopping for the next link", flush=True); return
    rows = []
    sel = [("", best, min(log, key=lambda r: r["val_loss"])["epoch"])]
    if best_auc.exists():                 # also the val-AUC-PR checkpoint (selection on val only)
        sel.append(("_selauc", best_auc, max(log, key=lambda r: r["val_aucpr"])["epoch"]))
    for suf, ck, be in sel:
        model.load_state_dict(torch.load(ck, map_location=dev))
        for split in ("val", "test_easy", "test_medium", "test_hard"):
            items = eval_items(split, a.K)
            Ls = np.array([len(it["days"]) for it in items])
            r = evaluate(model, mk(items, a.eval_bs, False), dev)
            g_mean = gmacs(model, dev, int(round(Ls.mean())))
            rows.append([name + suf, a.patch, a.head, a.K, a.lr, a.seed, split, f"{r['aucpr']:.4f}",
                         f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{Ls.mean():.1f}", f"{g_mean:.2f}", be])
            print(name + suf, split, r, f"history mean {Ls.mean():.1f} days, {g_mean:.1f} GMACs", flush=True)
    append_rows(rows, ["name", "patch", "head", "K", "lr", "seed", "split", "aucpr", "precision", "recall",
                       "hist_days", "gmacs", "best_epoch"])


if __name__ == "__main__":
    main()
