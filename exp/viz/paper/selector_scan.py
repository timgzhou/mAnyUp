"""Paper material, selector figure: rank PASTIS test tiles for showing why the selector works, from
the method figure's run (exp.viz.paper.method_scan RUNS). A good tile has
    space  easy and hard regions side by side, the crop-free pass's entropy high where its
           prediction is wrong (Spearman of window entropy against window loss, both shares)
    time   one growing season (Apr-Jun or Jul-Sep) clearly best and a winter season (Oct-Dec or
           Jan-Mar) worst by each season token's own prediction, and the readout's attention
           ranking the seasons the same way
    clean  every month present, no S2 nodata
Also reported: vary, the share of season cells whose most attended season differs from the tile's
most common one (whether the time choice changes within the tile).

    source env_setup/env_olmo.sh && python -m exp.viz.paper.selector_scan [--setup s8m4_qs0.5]

-> figures/paper/selector/scan_<setup>.pt (per-tile statistics) and scan_top_<setup>.png (contact
sheet: season composites, per-season predictions, pooled prediction, its entropy, label, attention)
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.viz.paper.method_scan import RUNS, build, clean  # noqa: E402
from manyup.mistr.data_cpu import loader  # noqa: E402
from manyup.mistr.selection import CoarsePass, season_maps, spatial_uncertainty  # noqa: E402

OUT = Path("figures/paper/selector")
SEASONS = ("Oct-Dec", "Jan-Mar", "Apr-Jun", "Jul-Sep")
GROWING, WINTER = (2, 3), (0, 1)


@torch.no_grad()
def tile_stats(model, selector, batch, cp):
    """-> per-sample dicts of the statistics the ranking uses (and the maps the sheet draws)."""
    ctx = CoarsePass.from_batch(model, batch)
    sel = selector(ctx)
    plan = sel.plan[0]
    out0 = ctx.out0
    tgt = batch.target.cuda().long()
    B, NS = ctx.B, ctx.NS
    ok = tgt >= 0
    pooled = out0.prediction.float()
    loss = F.cross_entropy(pooled, tgt.clamp(min=0), reduction="none") * ok
    ent = spatial_uncertainty(ctx)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sm = season_maps(model, out0.coarse_features)
    sm = sm.float().view(B, NS, *sm.shape[1:])                                  # (B, NS, C, H, W)
    pred_s = sm.argmax(2)                                                       # (B, NS, H, W)
    months = (F.one_hot(ctx.season.clamp(min=0), NS).float()
              * ctx.valid.float()[..., None]).sum(1)                           # (B, NS)
    a = model.readout0._score(out0.coarse_features.float()) + months.clamp(min=1).log()[:, :, None, None]
    a = a.masked_fill((months == 0)[:, :, None, None], float("-inf"))
    w = a.softmax(1)                                                            # (B, NS, gh, gw)
    loss_s = F.cross_entropy(sm.flatten(0, 1), tgt.clamp(min=0).repeat_interleave(NS, 0),
                             reduction="none").view(B, NS, *tgt.shape[1:])
    g = 64 // cp
    # each window's own loss per season (mean over its labelled pixels), for the time choice
    labw = F.avg_pool2d(ok.float()[:, None], cp)[:, 0]                          # (B, g, g)
    win_s = (F.avg_pool2d((loss_s * ok[:, None]).flatten(0, 1)[:, None], cp)[:, 0]
             .view(B, NS, g, g) / labw[:, None].clamp(min=1e-6))
    rows = []
    for b in range(B):
        k = plan.b == b
        picked = torch.zeros(g, g, dtype=torch.bool, device=tgt.device)
        picked[plan.py[k] // cp, plan.px[k] // cp] = True
        chosen = torch.full((g, g), -1, dtype=torch.long, device=tgt.device)
        chosen[plan.py[k] // cp, plan.px[k] // cp] = ctx.season[b, plan.t[k]]
        # time choice over the picked, labelled windows: diversity and regret saved vs random
        sel_w = picked & (labw[b] > 0.5)
        cs = chosen[sel_w]
        n_sel = int(sel_w.sum())
        if n_sel:
            share = torch.bincount(cs, minlength=NS).float() / n_sel
            L = win_s[b][:, sel_w].T.masked_fill((months[b] == 0)[None], float("nan"))  # (n, NS)
            mean_l = torch.nanmean(L, 1)
            min_l = torch.nan_to_num(L, nan=float("inf")).amin(1)
            got = L.gather(1, cs[:, None])[:, 0]
            saved = float(((mean_l - got).sum() / (mean_l - min_l).sum().clamp(min=1e-6)))
        else:
            share, saved = torch.zeros(NS), float("nan")
        okb = ok[b]
        n_ok = okb.float().sum().clamp(min=1)
        acc_s = ((pred_s[b] == tgt[b]) & okb).float().sum((1, 2)) / n_ok        # (NS,)
        acc_s = acc_s.masked_fill(months[b] == 0, float("nan"))
        we = F.avg_pool2d(ent[b][None, None], cp)[0, 0]
        wl = F.avg_pool2d(loss[b][None, None], cp)[0, 0]
        wv = F.avg_pool2d(okb.float()[None, None], cp)[0, 0] > 0.5
        rho = (spearmanr(we[wv].cpu(), wl[wv].cpu())[0] if int(wv.sum()) > 10 else float("nan"))
        wacc = F.avg_pool2d(((pooled[b].argmax(0) == tgt[b]) & okb).float()[None, None], cp)[0, 0]
        wacc = wacc / F.avg_pool2d(okb.float()[None, None], cp)[0, 0].clamp(min=1e-6)
        # per season cell: is the most attended season the one whose own map has the lowest loss?
        P = 64 // w.shape[-1]
        cl = F.avg_pool2d(loss_s[b] * okb, P) / F.avg_pool2d(okb.float()[None], P).clamp(min=1e-6)
        cv = F.avg_pool2d(okb.float()[None], P)[0] > 0.5
        best_cell = cl.masked_fill((months[b] == 0)[:, None, None], float("inf")).argmin(0)
        agree = float((w[b].argmax(0) == best_cell)[cv].float().mean()) if cv.any() else float("nan")
        wm = (w[b] * cv[None]).sum((1, 2)) / cv.sum().clamp(min=1)              # (NS,) attention
        top = w[b].argmax(0)[cv]            # share of cells whose top season is not the tile's mode
        vary = float((top != top.mode().values).float().mean()) if cv.any() else 0.0
        rows.append(dict(
            labelled=float(okb.float().mean()), picked=float(picked.float().mean()), rho=rho,
            easy=float(((wacc > 0.9) & wv & ~picked).float().mean()),
            hard=float(((wacc < 0.6) & wv).float().mean()),
            acc_s=acc_s.cpu(), attn=wm.cpu(), agree=agree, present=int(ctx.valid[b].sum()) >= 12, vary=vary,
            season_share=share.cpu(), mixed=1 - float(share.max()) if n_sel else 0.0,
            saved=saved, chosen=chosen.to(torch.int8).cpu(),
            acc0=float(((pooled[b].argmax(0) == tgt[b]) & okb).float().sum() / n_ok),
            ent=ent[b].half().cpu(), pred=pooled[b].argmax(0).to(torch.int8).cpu(),
            pred_s=pred_s[b].to(torch.int8).cpu(), w=w[b].half().cpu(),
            target=tgt[b].to(torch.int8).cpu(), picked_map=picked.cpu(),
            rgb=batch.ss.sentinel2_l2a[b][..., [2, 1, 0]].float().permute(2, 0, 1, 3).half()))
    return rows


def score(r):
    """Higher = better for the figure; -1 = unusable."""
    a, at = r["acc_s"], r["attn"]
    if not r["present"] or r["labelled"] < 0.5 or torch.isnan(a).any() or np.isnan(r["rho"]):
        return -1.0
    best, worst = int(a.argmax()), int(a.argmin())
    if best not in GROWING or worst not in WINTER or not 0.15 <= r["picked"] <= 0.6:
        return -1.0
    spread = float(a.max() - a.min())
    attn_ok = float(int(at.argmax()) == best) + float(int(at.argmin()) == worst)
    both = min(r["easy"], r["hard"])
    return r["rho"] + spread + 0.5 * attn_ok + r["agree"] + 2 * both + r["vary"]


def score_mixed(r):
    """The diverse-time ranking: picked windows split over seasons (mixed = 1 - the largest
    season's share), the choice better than random per window (saved: share of the random
    pick's regret avoided), plus the spatial story; -1 = unusable."""
    if (not r["present"] or r["labelled"] < 0.5 or np.isnan(r["rho"]) or np.isnan(r["saved"])
            or not 0.15 <= r["picked"] <= 0.6 or r["mixed"] < 0.25 or r["saved"] < 0.2):
        return -1.0
    return r["rho"] + 2 * r["mixed"] + r["saved"] + 2 * min(r["easy"], r["hard"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setup", default="s8m4_qs0.5", choices=tuple(RUNS))
    ap.add_argument("--limit", type=int, default=0, help="batches (0 = all)")
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--rank", default="season", choices=("season", "mixed"),
                    help="season: one growing season best, winter worst; mixed: the time choice "
                         "differs between picked windows")
    a = ap.parse_args()
    torch.manual_seed(0)
    task = TASKS["pastis"]
    dl = loader(task, "test", 16, 8, False)
    b0 = next(iter(dl))
    model, selector, cfg = build(RUNS[a.setup], (b0.ms, b0.ss))
    cp = cfg.select.crop_px
    rows, i0 = [], 0
    for bi, batch in enumerate(dl):
        if a.limit and bi >= a.limit:
            break
        for j, r in enumerate(tile_stats(model, selector, batch, cp)):
            r["id"] = dl.dataset.ds.sample_id(i0 + j)
            rows.append(r)
        i0 += batch.target.shape[0]
        if bi % 20 == 0:
            print(f"batch {bi}/{len(dl)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"run": RUNS[a.setup], "rows": rows}, OUT / f"scan_{a.setup}.pt")
    rank(rows, dl.dataset, a.setup, a.rank, a.top)


def rank(rows, ds, setup, how, top):
    sc = score if how == "season" else score_mixed
    usable = sum(sc(r) >= 0 for r in rows)
    order = [i for i in sorted(range(len(rows)), key=lambda i: -sc(rows[i]))[:3 * top]
             if sc(rows[i]) >= 0 and clean(ds, rows[i]["id"])][:top]
    print(f"{usable} of {len(rows)} tiles pass the filters")
    print("rank id              score  rho  easy hard picked agree vary mixed saved "
          "acc_s(OND JFM AMJ JAS) attn  picks per season")
    for j, i in enumerate(order):
        r = rows[i]
        print(f"{j:2d} {r['id']:15s} {sc(r):5.2f} {r['rho']:.2f} {r['easy']:.2f} {r['hard']:.2f} "
              f"{r['picked']:.2f}  {r['agree']:.2f} {r['vary']:.2f} {r['mixed']:.2f} {r['saved']:.2f}  {' '.join(f'{v:.2f}' for v in r['acc_s'])}  "
              f"{' '.join(f'{v:.2f}' for v in r['attn'])}  "
              f"{' '.join(f'{v:.2f}' for v in r['season_share'])}")
    contact(rows, order, OUT / f"scan_top_{how}_{setup}.png")
    return order


def contact(rows, order, path):
    """One row per tile: 4 season composites, 4 per-season predictions, pooled prediction,
    entropy (picked windows outlined), label, 4 attention maps."""
    tab = plt.get_cmap("tab20").colors
    pal = np.array([(0, 0, 0)] + [tab[i] for i in range(1, 19)] + [(1, 1, 1)])
    lab = lambda v: pal[np.where(v < 0, 19, v)]                                 # noqa: E731
    cols = 4 + 4 + 3 + 4
    fig, axs = plt.subplots(len(order), cols, figsize=(cols * 0.95, len(order) * 1.0))
    axs = np.atleast_2d(axs)
    for j, i in enumerate(order):
        r = rows[i]
        x = r["rgb"].float().numpy()                                            # (NS, H, W, 3)
        lo, hi = np.percentile(x, [2, 98])
        for s in range(4):
            axs[j, s].imshow(np.clip((x[s] - lo) / (hi - lo), 0, 1))
            axs[j, 4 + s].imshow(lab(r["pred_s"][s].long().numpy()))
            axs[j, 11 + s].imshow(r["w"][s].float().numpy(), cmap="viridis", vmin=0, vmax=1)
        axs[j, 8].imshow(lab(r["pred"].long().numpy()))
        axs[j, 9].imshow(r["ent"].float().numpy(), cmap="magma")
        pk = np.kron(r["picked_map"].numpy(), np.ones((64 // r["picked_map"].shape[0],) * 2))
        axs[j, 9].contour(pk, levels=[0.5], colors="cyan", linewidths=0.4)
        axs[j, 10].imshow(lab(r["target"].long().numpy()))
        axs[j, 0].set_ylabel(f"{j} {r['id']}", fontsize=5, rotation=0, ha="right")
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for c, t in enumerate([f"img {s}" for s in SEASONS] + [f"pred {s}" for s in SEASONS]
                          + ["pooled", "entropy+picks", "label"] + [f"attn {s}" for s in SEASONS]):
        axs[0, c].set_title(t, fontsize=5)
    fig.subplots_adjust(0.08, 0.01, 0.99, 0.97, 0.04, 0.04)
    fig.savefig(path, dpi=140)
    print(path)


if __name__ == "__main__":
    main()
