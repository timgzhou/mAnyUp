"""Train / evaluate a fixed-resolution FireViT on DailyWildfireCAN (3-day protocol).

Recipe = the authors' (src/train.py, configs/utae.yaml): focal (alpha .85, gamma 2) + dice
loss, 0.5 each; AdamW lr 1e-3 wd 1e-4; 1 epoch linear warm-up (x0.1 -> 1) then cosine; 20
epochs, batch 16; best checkpoint by validation loss. Metric = theirs (src/evaluator.py):
AUC-PR over all test pixels pooled, torchmetrics BinaryPrecisionRecallCurve(thresholds=200)
+ sklearn trapezoid (NaN precision -> 1), and precision / recall at 0.5.
Resumable (train.max_hours, chain <= 3 h jobs); one CSV row per test split in
results/wildfire/vit.csv with GMACs per sample.

    python -m exp.wildfire.train --index                 # build split indices once (CPU)
    python -m exp.wildfire.train --patch 16 --name p16_lr1e-3
"""
import argparse
import io
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import auc
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import BinaryPrecision, BinaryPrecisionRecallCurve, BinaryRecall

from exp.bench.flop_trace import count_macs
from exp.wildfire import data as D
from exp.wildfire import store as S
from exp.wildfire.vit import FireViT

CKPT = Path("checkpoints/wildfire")
RESULTS = Path("results/wildfire/vit.csv")


def index_path(split, T):
    return D.ROOT / f"index_T{T}_{split}.json"


class FireDS(Dataset):
    """Samples from the compact store (exp.wildfire.store; equal to the raw-h5 rebuild)."""
    def __init__(self, split, T=3):
        self.s = json.load(open(index_path(split, T)))

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        x, y = S.load(self.s[i])
        return torch.from_numpy(x), torch.from_numpy(y)


def loss_fn(logits, y):
    y = y.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    pt = torch.exp(-bce)
    focal = (torch.where(y == 1, 0.85, 0.15) * (1 - pt) ** 2 * bce).mean()
    p = torch.sigmoid(logits).reshape(-1)
    dice = 1 - (2 * (p * y.reshape(-1)).sum() + 1.0) / (p.sum() + y.sum() + 1.0)
    return 0.5 * focal + 0.5 * dice


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    curve = BinaryPrecisionRecallCurve(thresholds=200).to(dev)
    prec, rec = BinaryPrecision().to(dev), BinaryRecall().to(dev)
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[:, 0].float()
        tot += loss_fn(logits, y).item(); n += 1
        pr = torch.sigmoid(logits)
        curve.update(pr, y.long()); prec.update((pr > 0.5).long(), y.long()); rec.update((pr > 0.5).long(), y.long())
    P, R, _ = curve.compute()
    return dict(loss=tot / max(n, 1), aucpr=float(auc(R.cpu().numpy(), np.nan_to_num(P.cpu().numpy(), nan=1.0))),
                precision=prec.compute().item(), recall=rec.compute().item())


def gmacs(model, dev, T=3):
    x = torch.zeros(1, T, D.N_CHANNELS, 256, 256, device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), count_macs() as c:
        model(x)
    return c.total / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--head", default="linear", choices=["linear", "mask", "conv"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_hours", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    if a.index:
        mapper, ids = D.load_mapper(), D.load_split_ids()
        for split in D.SPLITS:
            if split not in ids:
                print("no ids for", split); continue
            idx = D.build_index(mapper, ids[split], a.T)
            json.dump(idx, open(index_path(split, a.T), "w"))
            print(split, len(idx), "samples", flush=True)
        return

    name = a.name or f"p{a.patch}_d{a.dim}x{a.depth}{'' if a.head == 'linear' else '_' + a.head}_lr{a.lr:g}_s{a.seed}"
    if RESULTS.exists() and any(l.startswith(name + ",") for l in open(RESULTS)):
        print("done:", name, "already in", RESULTS); return
    torch.manual_seed(a.seed)
    dev = "cuda"
    t0 = time.time()
    model = FireViT(a.patch, a.dim, a.depth, a.heads, T=a.T, head=a.head).to(dev)
    mk = lambda s, sh: DataLoader(FireDS(s, a.T), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
                                  pin_memory=True, persistent_workers=True, drop_last=sh)
    train, val = mk("train", True), mk("val", False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(train), len(train)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - warm)], milestones=[warm])
    CKPT.mkdir(parents=True, exist_ok=True)
    last, best = CKPT / f"{name}_last.pt", CKPT / f"{name}_best.pt"
    ep0, best_val, log = 0, math.inf, []
    if last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ep0, best_val, log = ck["epoch"], ck["best_val"], ck["log"]
        print(f"resume at epoch {ep0}, best val loss {best_val:.4f}", flush=True)
    for ep in range(ep0, a.epochs):
        model.train(); te, tl = time.time(), 0.0
        for i, (x, y) in enumerate(train):
            x, y = x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)[:, 0].float()
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item()
        v = evaluate(model, val, dev)
        log.append(dict(epoch=ep + 1, train_loss=tl / len(train), **{f"val_{k}": x for k, x in v.items()}))
        print(f"epoch {ep + 1}/{a.epochs} train {tl / len(train):.4f} val loss {v['loss']:.4f} "
              f"aucpr {v['aucpr']:.4f} | {(time.time() - te) / 60:.1f} min", flush=True)
        if v["loss"] < best_val:
            best_val = v["loss"]; torch.save(model.state_dict(), best)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, best_val=best_val, log=log), last)
        el = time.time() - t0
        if ep + 1 < a.epochs and el + el / (ep + 1 - ep0) > a.max_hours * 3600:   # next epoch would overrun
            print("time budget: stopping for the next link", flush=True); return
    if not best.exists():
        return
    model.load_state_dict(torch.load(best, map_location=dev))
    g = gmacs(model, dev, a.T)
    be = min(log, key=lambda r: r["val_loss"])["epoch"]
    rows = []
    for split in ("val", "test_easy", "test_medium", "test_hard"):
        if not index_path(split, a.T).exists():
            continue
        r = evaluate(model, mk(split, False), dev)
        rows.append([name, a.patch, a.dim, a.depth, a.lr, a.seed, split, f"{r['aucpr']:.4f}",
                     f"{r['precision']:.4f}", f"{r['recall']:.4f}", a.T * (256 // a.patch) ** 2, f"{g:.2f}", be])
        print(split, r, flush=True)
    append_rows(rows)


def append_rows(rows):
    """Append to RESULTS under a mkdir lock (atomic on the shared FS) with an atomic rewrite: two runs
    appending at once on NFS/Lustre zero-filled one run's rows (2026-11-19)."""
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
        old = RESULTS.read_text() if RESULTS.exists() else ",".join(
            ["name", "patch", "dim", "depth", "lr", "seed", "split", "aucpr", "precision", "recall",
             "tokens", "gmacs", "best_epoch"]) + "\n"
        buf = io.StringIO(); csv.writer(buf, lineterminator="\n").writerows(rows)
        tmp = RESULTS.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(old + buf.getvalue()); os.replace(tmp, RESULTS)
    finally:
        lock.rmdir()

if __name__ == "__main__":
    main()
