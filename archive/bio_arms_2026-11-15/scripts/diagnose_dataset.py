"""Why does MiSTR gain less on some datasets? One trained MiSTR checkpoint on one split
(2026-11-15). Any task kind; per-pixel label loss = cross-entropy / squared error (standardized).

    python -m exp.mistr.diagnose_dataset --ckpts <stem> [<stem> ...] [--split test] [--limit 0]
        [--out results/diagnostics/dataset_<tag>.json]

Reported per checkpoint (sums over the split, labelled pixels only):
  area           share of pixels some crop covers
  pick_share     share of the coarse pass's total loss inside the crops
  oracle_share   the same for the top windows by coarse loss at the same area per sample
                 (window_px lattice from the tile corner: a ceiling for "where")
  px_top_share   share of coarse loss in the top `area` share of pixels (error concentration)
  red_in         1 - final / coarse loss inside the crops (what the crops fix there)
  red_total      1 - final / coarse loss overall
  fill_*         (S2 tasks) crops whose S2 window is constant over its pixels in every band
                 (fill frames, see biomassters-s2-fill): share of crops; red_in by the window's
                 share of fill months (none / some / all)
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.common.tasks import IGNORE
from exp.mistr.diagnose_warmup import load_run, make_selector
from exp.mistr.train import crop_mask
from manyup.mistr.selection import CoarsePass, pixel_label_loss
from manyup.mistr.windows import TILE


def labelled(task, target):
    if task.kind == "classification":
        return target != IGNORE
    y = target[:, 0] if target.ndim == 4 else target
    return ~torch.isnan(y.float())


def s2_months(ms):
    """The monthly S2 sample (B, H, W, T, C) or None."""
    x = getattr(ms, "sentinel2_l2a", None)
    return None if x is None else x


@torch.no_grad()
def diagnose(stem, split, limit):
    cfg, task, model, st = load_run(stem)
    from manyup.mistr.data import gpu_loader
    bs = cfg.train.batch_size or task.batch_size[16]
    dl = gpu_loader(task, split, bs, 8, False)
    wp = cfg.model.window_px
    S = {}

    def add(k, v):
        S[k] = S.get(k, 0.0) + float(v)

    sel = None
    mc, mf = task.meter(), task.meter()
    for i, batch in enumerate(dl):
        if limit and i >= limit:
            break
        if sel is None:
            sel = make_selector(task, cfg, model, (batch.ms, batch.ss), st)
        target = batch.target.cuda()
        ctx = CoarsePass.from_batch(model, batch)
        s = sel(ctx)
        plans = s.plan if isinstance(s.plan, list) else [s.plan]
        coarse = ctx.out0.prediction.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.ms, batch.ss, batch.season, batch.present, s.plan, s.logw,
                        batch.dates, ctx.coarse_tokens, ctx.coarse_cache).prediction.float()
        mc.update(coarse, target); mf.update(out, target)
        lab = labelled(task, target).float()
        Lc = pixel_label_loss(coarse, target) * lab
        Lf = pixel_label_loss(out, target) * lab
        B = Lc.shape[0]
        m = crop_mask(plans, B, Lc.device).float() * lab
        add("px", lab.sum()); add("in_px", m.sum())
        add("Lc", Lc.sum()); add("Lc_in", (Lc * m).sum())
        add("Lf", Lf.sum()); add("Lf_in", (Lf * m).sum())
        # oracle at the same area per sample: top windows of a wp lattice by coarse loss
        win = F.avg_pool2d(Lc[:, None], wp, wp, ceil_mode=True)[:, 0].flatten(1) * wp * wp
        n = (m.flatten(1).sum(1) / (wp * wp)).round().long()
        srt = win.sort(1, descending=True).values
        ar = torch.arange(srt.shape[1], device=srt.device)[None]
        add("Lc_oracle", (srt * (ar < n[:, None])).sum())
        # pixel concentration at the same area
        flat = Lc.flatten()
        k = int(m.sum().item())
        if k:
            add("Lc_toppx", flat.topk(min(k, flat.numel())).values.sum())
        # fill crops
        x = s2_months(batch.ms)
        if x is not None:
            x = x.cuda() if not x.is_cuda else x
            for p in plans:
                if not len(p.b):
                    continue
                kk = p.patch
                b, t = p.b.to(x.device), p.t.to(x.device)
                y0 = p.py.to(x.device).clamp(0, TILE - kk)
                x0 = p.px.to(x.device).clamp(0, TILE - kk)
                ar2 = torch.arange(kk, device=x.device)
                Y = (y0[:, None] + ar2)[:, :, None].expand(-1, kk, kk)
                X = (x0[:, None] + ar2)[:, None, :].expand(-1, kk, kk)
                v = x[b[:, None, None], Y, X, t[:, None, None]].float()       # (N, k, k, C)
                fill = v.flatten(1, 2).std(1).amax(-1) < 1e-4                  # (N,)
                add("crops", len(fill)); add("fill_crops", fill.sum())
                # per window (b, py, px): share of its months that are fill
                key = (b * TILE + p.py.to(x.device) + 1) * 4 * TILE + p.px.to(x.device) + 1
                uk, inv = key.unique(return_inverse=True)
                fsh = torch.zeros(len(uk), device=x.device).index_add_(0, inv, fill.float())
                cnt = torch.zeros(len(uk), device=x.device).index_add_(0, inv,
                                                                      torch.ones_like(fill.float()))
                fsh = fsh / cnt
                first = torch.zeros(len(uk), dtype=torch.long, device=x.device).scatter_(
                    0, inv, torch.arange(len(inv), device=x.device))
                for name, sel_w in (("none", fsh == 0), ("some", (fsh > 0) & (fsh < 1)),
                                    ("all", fsh == 1)):
                    for j in first[sel_w].tolist():
                        yy = max(int(p.py[j]), 0); xx = max(int(p.px[j]), 0)
                        bb = int(p.b[j])
                        lc = Lc[bb, yy:yy + kk, xx:xx + kk].sum()
                        lf = Lf[bb, yy:yy + kk, xx:xx + kk].sum()
                        add(f"win_{name}", 1); add(f"Lc_{name}", lc); add(f"Lf_{name}", lf)
    r = {"run": stem, "task": task.name, "area": S["in_px"] / S["px"],
         "pick_share": S["Lc_in"] / S["Lc"], "oracle_share": S["Lc_oracle"] / S["Lc"],
         "px_top_share": S.get("Lc_toppx", 0) / S["Lc"],
         "red_in": 1 - S["Lf_in"] / max(S["Lc_in"], 1e-9), "red_total": 1 - S["Lf"] / S["Lc"],
         "coarse_loss_px": S["Lc"] / S["px"],
         "primary_coarse": mc.compute()["primary"], "primary_final": mf.compute()["primary"]}
    if "crops" in S:
        r["fill_crop_share"] = S["fill_crops"] / S["crops"]
        for name in ("none", "some", "all"):
            if S.get(f"win_{name}"):
                r[f"win_share_{name}"] = S[f"win_{name}"] / sum(S.get(f"win_{n}", 0)
                                                                 for n in ("none", "some", "all"))
                r[f"red_in_{name}"] = 1 - S[f"Lf_{name}"] / max(S[f"Lc_{name}"], 1e-9)
                r[f"coarse_loss_win_{name}"] = S[f"Lc_{name}"] / S[f"win_{name}"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = []
    for stem in a.ckpts:
        r = diagnose(stem, a.split, a.limit)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}),
              flush=True)
        res.append(r)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
