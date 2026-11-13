"""Paper material, selector gallery: the top tiles of each dataset for the selector figure
(exp.viz.paper.selector_figure's layout), chosen and drawn the same way on PASTIS, PLANTEUR,
BioMassters and YieldSAT with each task's plotted S8+S4 q_s 1/2 run (PASTIS: the method figure's
run, method_scan RUNS["s8m4_qs0.5"]).

A tile qualifies when 15-60% of its windows are selected, its window uncertainty ranks with its
window loss (Spearman >= .3), the selected windows split over seasons (the largest season's share
<= .75) and their chosen seasons avoid >= 20% of a random season's extra loss, MiSTR improves it,
and no S2 nodata enters its composites; among those, the best by MiSTR's gain (classification:
pixel accuracy; regression: relative RMSE) with >= 2x as many improved as worsened pixels and no
washed-out season (median composite) are drawn.

    source env_setup/env_olmo.sh && python -m exp.viz.paper.selector_gallery \\
        [--tasks pastis planteur biomassters yieldsat_raw] [--top 4] [--max_tiles 4000]

-> figures/selector_gallery/<task>/<rank>_<tile>.png, scan_<task>.pt (per-tile stats),
ranking.txt. Regression panels: the uncertainty is the variance across seasons of the season
tokens' own maps (selectors.spatial_uncertainty), losses are absolute errors in the target's units,
and a pixel is improved / worsened when MiSTR's absolute error is lower / higher by > 0.1 target
standard deviations.
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.viz.paper.method_scan import RUNS, build  # noqa: E402
from exp.viz.paper.selector_figure import LR, SEL, VOID, FIXED, BROKEN, stripes  # noqa: E402
from manyup.data.temporal import All  # noqa: E402
from manyup.mistr.data_cpu import Collate, Paired  # noqa: E402
from manyup.mistr.selection import CoarsePass, season_maps, spatial_uncertainty  # noqa: E402

OUT = pathlib.Path("figures/selector_gallery")
MON = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
UNIT = {"biomassters": "Mg/ha", "yieldsat_raw": "t/ha"}
TOL = 0.1                   # regression: |error| change (target std) counted as improved / worsened


def run_of(task):
    if task == "pastis":
        return RUNS["s8m4_qs0.5"]
    f = [p for p in glob.glob(f"checkpoints/mixres_{task}_ps8_quadg-skip-qs0.5-qt0.5-hhone-crop-"
                              f"score-xhr-s1o[0-9]*_n0_c4_seed0_*.pt") if "_state" not in p]
    if len(f) != 1:
        raise SystemExit(f"{task}: expected one plotted checkpoint, found {f}")
    return pathlib.Path(f[0]).stem


def scale_of(task):
    """(mean, std) of a regression target (its standardization), None for classification."""
    m = TASKS[task].meter()
    if hasattr(m, "std"):
        return m.mean, m.std
    if hasattr(m, "scale"):
        return 0.0, m.scale
    return None


def target_map(task, batch):
    """(B, H, W): classification long (-1 void); regression standardized float (NaN void)."""
    t = batch.target.cuda()
    if TASKS[task].kind == "classification":
        return t.long()
    t = t.float()
    return t[:, 0] if t.ndim == 4 else t


@torch.no_grad()
def passes(model, selector, task, batch, cp):
    """Both passes of a batch and everything the ranking and the figure read, per sample."""
    cls = TASKS[task].kind == "classification"
    ctx = CoarsePass.from_batch(model, batch)
    sel = selector(ctx)
    plan = sel.plan[0]
    out = model(batch.ms, batch.ss, batch.season, batch.present, sel.plan, None, None,
                ctx.coarse_tokens, ctx.coarse_cache)
    out0 = ctx.out0
    tgt = target_map(task, batch)
    B, NS = ctx.B, ctx.NS
    ok = tgt >= 0 if cls else torch.isfinite(tgt)
    t0 = tgt.clamp(min=0) if cls else torch.nan_to_num(tgt)

    def err(logits):        # per-pixel loss: cross-entropy, or |error| (standardized)
        if cls:
            return F.cross_entropy(logits.float(), t0, reduction="none")
        return (logits.float()[:, 0] - t0).abs()
    e0, e1 = err(out0.prediction), err(out.prediction)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sm = season_maps(model, out0.coarse_features).float()                              # (B NS, C, H, W)
    tr = t0.repeat_interleave(NS, 0)                    # each season token's own map vs the label
    es = (F.cross_entropy(sm, tr, reduction="none") if cls else (sm[:, 0] - tr).abs())
    es = es.view(B, NS, *tgt.shape[1:])
    u = spatial_uncertainty(ctx)
    months = (F.one_hot(ctx.season.clamp(min=0), NS).float() * ctx.valid.float()[..., None]).sum(1)
    g = 64 // cp
    labw = F.avg_pool2d(ok.float()[:, None], cp)[:, 0]
    win_s = (F.avg_pool2d((es * ok[:, None]).flatten(0, 1)[:, None], cp)[:, 0].view(B, NS, g, g)
             / labw[:, None].clamp(min=1e-6))
    rows = []
    for b in range(B):
        k = plan.b == b
        chosen = torch.full((g, g), -1, dtype=torch.long, device=tgt.device)
        chosen[plan.py[k] // cp, plan.px[k] // cp] = ctx.season[b, plan.t[k]]
        picked = chosen >= 0
        okb = ok[b]
        n_ok = int(okb.sum())
        if cls:
            r0 = (out0.prediction[b].argmax(0) == tgt[b]) & okb
            r1 = (out.prediction[b].argmax(0) == tgt[b]) & okb
            better, worse = r1 & ~r0, r0 & ~r1
            gain = float((r1.sum() - r0.sum()) / max(n_ok, 1))
        else:
            better = (e1[b] < e0[b] - TOL) & okb
            worse = (e1[b] > e0[b] + TOL) & okb
            rm0 = float((e0[b][okb] ** 2).mean().sqrt()) if n_ok else float("nan")
            rm1 = float((e1[b][okb] ** 2).mean().sqrt()) if n_ok else float("nan")
            gain = 1 - rm1 / rm0 if n_ok and rm0 > 0 else float("nan")
        wu = F.avg_pool2d(u[b][None, None].float(), cp)[0, 0]
        wl = F.avg_pool2d((e0[b] * okb)[None, None], cp)[0, 0] / labw[b].clamp(min=1e-6)
        wv = labw[b] > 0.5
        rho = spearmanr(wu[wv].cpu(), wl[wv].cpu())[0] if int(wv.sum()) > 10 else float("nan")
        sel_w = picked & wv
        cs = chosen[sel_w]
        if len(cs):
            share = torch.bincount(cs, minlength=NS).float() / len(cs)
            L = win_s[b][:, sel_w].T.masked_fill((months[b] == 0)[None], float("nan"))
            mean_l = torch.nanmean(L, 1)
            min_l = torch.nan_to_num(L, nan=float("inf")).amin(1)
            got = L.gather(1, cs[:, None])[:, 0]
            saved = float((mean_l - got).sum() / (mean_l - min_l).sum().clamp(min=1e-6))
        else:
            share, saved = torch.zeros(NS), float("nan")
        s2 = batch.ms.sentinel2_l2a[b]
        rows.append(dict(
            labelled=n_ok / okb.numel(), picked=float(picked.float().mean()), rho=float(rho),
            mixed=1 - float(share.max()) if len(cs) else 0.0, saved=saved, gain=gain,
            better=int(better.sum()), worse=int(worse.sum()),
            nodata=bool((s2 < -100).any()), used=(months[b] > 0).cpu(),
            # what the figure draws
            target=tgt[b].cpu(), pred0=out0.prediction[b].float().cpu(), pred1=out.prediction[b].float().cpu(),
            e0=torch.where(okb, e0[b], torch.nan).cpu(), u=u[b].float().cpu(),
            win_s=win_s[b].masked_fill(labw[b][None] < 0.25, float("nan")).cpu(),
            chosen=chosen.cpu(), better_map=better.cpu(), worse_map=worse.cpu(), ok=okb.cpu(),
            month=batch.ms.timestamps[b, :, 1].clone(), year=batch.ms.timestamps[b, :, 2].clone(),
            season_of=ctx.season[b].cpu(), valid=ctx.valid[b].cpu()))
    return rows


MIN_RHO, MAX_WHITE = 0.3, 0.10     # (main --min_rho / --max_white)


def qualifies(r):
    return (0.15 <= r["picked"] <= 0.6 and r["labelled"] >= 0.3 and np.isfinite(r["rho"])
            and r["rho"] >= MIN_RHO and r["mixed"] >= 0.25 and np.isfinite(r["saved"])
            and r["saved"] >= 0.2 and np.isfinite(r["gain"]) and r["gain"] > 0 and not r["nodata"])


def season_names(r, NS):
    """Each season slot's months, e.g. Apr–Jun (plus the year when the series spans two)."""
    names = []
    for s in range(NS):
        idx = [i for i in range(len(r["season_of"])) if int(r["season_of"][i]) == s]
        if not idx:
            names.append(f"season {s}")
            continue
        m0, m1 = int(r["month"][idx[0]]), int(r["month"][idx[-1]])
        names.append((f"{MON[m0]}–{MON[m1]}", int(r["year"][idx[0]])))
    # the year only where two slots would share a name (YieldSAT's two seasons of a year)
    dup = {n for n, _ in names if sum(m == n for m, _ in names) > 1}
    return [f"{n} {y % 100:02d}" if n in dup else n for n, y in names]


CLEAR_Q = 0.3              # display composite: this quantile of each pixel's clear dates
SCL_CLOUD = (3, 8, 9, 10)  # Sentinel-2 scene classes: cloud shadow, cloud medium / high, cirrus


def clear_composites(raw, axis, fallback):
    """Per step of axis: the CLEAR_Q quantile of each pixel's dates in it, cloudy dates dropped
    where the data has a mask (BioMassters cloud_prob > 50, YieldSAT SCL cloud classes), and
    nodata (< -100) and pixels the data marks invalid (pixel_valid) dropped everywhere. Clouds
    are bright, so a low quantile keeps a clear date while fewer than ~70% of a pixel's dates
    are cloudy; the median (method_parts) turns to cloud past 50%. A pixel with no valid date:
    NaN (drawn grey); a step with no date at all: fallback. Display only."""
    x = raw.data.float().numpy().copy()
    x[x < -100] = np.nan
    if raw.pixel_valid is not None:
        x[np.broadcast_to(~raw.pixel_valid.bool().numpy()[:, None], x.shape)] = np.nan
    # constant fill (BioMassters' swath edges, some marked valid): a pixel whose every band
    # equals its right and lower neighbours' is no image
    flat = np.zeros(x.shape[:1] + x.shape[2:], bool)
    eq_x = (x[:, :, :, 1:] == x[:, :, :, :-1]).all(1)                       # (T, H, W - 1)
    eq_y = (x[:, :, 1:, :] == x[:, :, :-1, :]).all(1)                       # (T, H - 1, W)
    both = eq_x[:, :-1, :] & eq_y[:, :, :-1]                                # (T, H - 1, W - 1)
    flat[:, :-1, :-1] |= both
    flat[:, 1:, 1:] |= both                     # (the edge row / column of a fill region)
    x[np.broadcast_to(flat[:, None], x.shape)] = np.nan
    aux = raw.aux or {}
    if "cloud_prob" in aux:
        x[np.broadcast_to((aux["cloud_prob"].numpy() > 50)[:, None], x.shape)] = np.nan
    if "scl" in aux:
        x[np.broadcast_to(np.isin(aux["scl"].numpy(), SCL_CLOUD)[:, None], x.shape)] = np.nan
    day = raw.time.start.numpy()
    out = []
    for k in range(len(axis.start)):
        j = (day >= int(axis.start[k])) & (day <= int(axis.end[k]))
        # a pixel with dates but no valid one stays NaN (grey): the fallback would bring back
        # the fill values; the fallback is for steps with no date at all
        out.append(np.nanquantile(x[j], CLEAR_Q, 0) if j.any() else fallback[k].numpy())
    return torch.from_numpy(np.stack(out)).float()


def rgb_seasons(task, tid, ds, raw_ds):
    """Clear-date composites of each season slot (display only) and the per-tile RGB stretch."""
    months, seasons = ds[ds.ds.index_of(tid)]
    mm, sm = months.modalities["S2"], seasons.modalities["S2"]
    raw = raw_ds[raw_ds.index_of(tid)].modalities["S2"]
    bi = [list(raw.bands).index(b) for b in ("B04", "B03", "B02")]
    # 0 = no data (YieldSAT: outside the field mask): out of the medians, the stretch, grey
    raw.data.masked_fill_(raw.data == 0, -10000)
    nan0 = lambda d: d.float().masked_fill(d == 0, float("nan"))                # noqa: E731
    s2m = clear_composites(raw, mm.time, nan0(mm.data))
    s2s = clear_composites(raw, sm.time, nan0(sm.data))
    x = np.nanmedian(s2s[:, bi].numpy(), 0)     # (the seasons drawn set the stretch)
    lo, hi = np.nanpercentile(x, 1), np.nanpercentile(x, 99.5) * 1.15

    per_season = False      # (one stretch for every season: cloud dates are masked out now)

    def rgb(f):
        y = f[bi].numpy().transpose(1, 2, 0)
        a, z = ((np.nanpercentile(y, 1), np.nanpercentile(y, 99.5) * 1.15)
                if per_season and np.isfinite(y).any() else (lo, hi))
        out = np.clip((y - a) / (z - a + 1e-9), 0, 1) ** 0.9
        out[~np.isfinite(y).all(-1)] = VOID
        return out
    # a season with no S2 frame of its own: None (its fallback is the monthly mean, empty there)
    day = raw.time.start.numpy()
    has = [bool(((day >= int(sm.time.start[k])) & (day <= int(sm.time.end[k]))).any())
           for k in range(s2s.shape[0])]
    # (BioMassters' winters have frames, but dark ones that hold no image: treated as none)
    out = [rgb(s2s[s]) if has[s] else None for s in range(s2s.shape[0])]
    return [o if o is not None and np.nanmean(o) > 0.03 else None for o in out]


def render(task, r, rgbs, names, cp, path):
    cls = TASKS[task].kind == "classification"
    used = [s for s in range(len(names)) if bool(r["used"][s])]
    if cls:
        tab = plt.get_cmap("tab20").colors
        pal = np.array([(0, 0, 0)] + [tab[i] for i in range(1, 19)] + [VOID])
        val = lambda v: pal[np.where(v < 0, 19, v)]                             # noqa: E731
        pred = lambda lg: lg.argmax(0).numpy()                                  # noqa: E731
        tgt = r["target"].numpy()
    else:
        mean, std = scale_of(task)
        unit = UNIT.get(task, "")
        tgt = r["target"].numpy() * std + mean
        vmin, vmax_v = np.nanpercentile(tgt, [2, 98])
        vcm = plt.get_cmap("YlGn").copy()
        vcm.set_bad(VOID)
        val = None
        pred = lambda lg: np.where(np.isfinite(tgt), lg[0].numpy() * std + mean, np.nan)  # noqa: E731
    loss_scale = 1.0 if cls else std
    e0 = r["e0"].numpy() * loss_scale
    ws = r["win_s"].numpy() * loss_scale
    lmax = float(np.nanpercentile(np.concatenate([e0.ravel(), ws[used].ravel()]), 98))
    lcm = plt.get_cmap("magma").copy()
    lcm.set_bad(VOID)
    picked = r["chosen"].numpy() >= 0
    okp = r["ok"].numpy()
    change = np.ones(okp.shape + (3,))
    change[~okp] = VOID
    change[r["better_map"].numpy()] = FIXED
    change[r["worse_map"].numpy()] = BROKEN

    def img(ax, x, **kw):
        ax.imshow(x, interpolation="nearest", **kw)

    def value(ax, x):
        img(ax, val(x)) if cls else img(ax, x, cmap=vcm, vmin=vmin, vmax=vmax_v)

    ltxt = "loss" if cls else "abs. error"
    utxt = "entropy" if cls else "season variance"
    panels = {"label": (lambda ax: value(ax, tgt), "label"),
              "lr_pred": (lambda ax: value(ax, pred(r["pred0"])), LR + " attention-\npooled prediction")}
    for s in used:
        def inp(ax, s=s):
            if rgbs[s] is None:         # no S2 image in the season (BioMassters' winters)
                img(ax, np.ones((64, 64, 3)) * np.array(VOID))
                ax.text(32, 32, "no S2 image", ha="center", va="center", fontsize=6.5,
                        color="0.3")
            else:
                img(ax, rgbs[s])
        panels[f"in{s}"] = (inp, f"{names[s]} input")

        def sl(ax, s=s):
            img(ax, np.kron(ws[s], np.ones((cp, cp))), cmap=lcm, vmin=0, vmax=lmax)
            stripes(ax, r["chosen"].numpy() == s)
        panels[f"sl{s}"] = (sl, f"{names[s]} token {ltxt}")

    def lrloss(ax):
        img(ax, e0, cmap=lcm, vmin=0, vmax=lmax)
        stripes(ax, picked)

    def unc(ax):
        img(ax, r["u"].numpy(), cmap="viridis")
        stripes(ax, picked)

    def chg(ax):
        img(ax, change)
        stripes(ax, picked)
    panels.update({"lr_loss": (lrloss, LR + f" {ltxt}"), "unc": (unc, LR + f" {utxt}"),
                   "mistr": (lambda ax: value(ax, pred(r["pred1"])), "MiSTR prediction"),
                   "chg": (chg, "MiSTR " + ("accuracy" if cls else "error") + " change")})
    cols = [("label", "lr_pred")] + [(f"in{s}", f"sl{s}") for s in used] \
        + [("lr_loss", "unc"), ("mistr", "chg")]
    n = len(cols)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Liberation Serif", "Times"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7,
                         "hatch.linewidth": 0.6}):
        fig = plt.figure(figsize=(1.2 * n + 0.1, 3.1))
        gs = fig.add_gridspec(2, n + 1, width_ratios=[1] * (n - 1) + [0.12, 1], left=0.01,
                              right=0.99, top=0.9, bottom=0.2, wspace=0.06, hspace=0.32)
        axs = {}
        for j, (top, bot) in enumerate(cols):
            c = j if j < n - 1 else n
            for i, name in enumerate((top, bot)):
                ax = fig.add_subplot(gs[i, c])
                panels[name][0](ax)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(panels[name][1], fontsize=6.5, pad=2, linespacing=0.95)
                axs[name] = ax
        x0, x1 = axs["lr_loss"].get_position().x1, axs["mistr"].get_position().x0
        fig.add_artist(plt.Line2D([(x0 + x1) / 2] * 2, [0.06, 0.97], color="0.35", lw=0.8,
                                  transform=fig.transFigure))

        def cbar(cmap, norm, under, label):
            p0, p1 = axs[under[0]].get_position(), axs[under[-1]].get_position()
            cax = fig.add_axes([p0.x0, 0.105, p1.x1 - p0.x0, 0.022])
            fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax,
                         orientation="horizontal").set_label(label, fontsize=6, labelpad=1.5)
            cax.tick_params(labelsize=5.5, length=2, pad=1)

        cbar(lcm, plt.Normalize(0, lmax), [f"sl{used[0]}", f"sl{used[-1]}"],
             ("cross-entropy loss" if cls else f"absolute error ({unit})")
             + " (token and " + LR + f" {ltxt})")
        cbar(plt.get_cmap("viridis"), plt.Normalize(float(r["u"].min()), float(r["u"].max())),
             ["unc"], utxt)
        sel_h = Patch(facecolor="0.15", edgecolor=SEL, hatch="////", linewidth=0.9)
        sel_t = "selected window\n(token panels: windows\nthat chose this season)"
        p = axs["chg"].get_position()
        lab_b, lab_w = (("fixed (wrong → right)", "broken (right → wrong)") if cls
                        else (f"error down > {TOL:g} SD", f"error up > {TOL:g} SD"))
        hs = [Patch(facecolor=FIXED), Patch(facecolor=BROKEN),
              Patch(facecolor="white", edgecolor="0.6", linewidth=0.5)]
        ts = [f"{lab_b}: {r['better']} px", f"{lab_w}: {r['worse']} px", "unchanged"]
        if cls:
            q = axs["lr_pred"].get_position()
            fig.legend([sel_h], [sel_t], loc="upper left", bbox_to_anchor=(q.x0 - 0.005, 0.16),
                       frameon=False, fontsize=5.5, handlelength=1.6, handleheight=1.6,
                       borderaxespad=0)
        else:
            cbar(vcm, plt.Normalize(vmin, vmax_v), ["lr_pred"], f"value ({unit})")
            hs, ts = [sel_h] + hs, ["selected window"] + ts
        fig.legend(hs, ts, loc="upper left", bbox_to_anchor=(p.x0 - 0.005, 0.16), frameon=False,
                   fontsize=5.5, handlelength=1.2, handleheight=1.0, borderaxespad=0,
                   labelspacing=0.3)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def white_share(rgbs, used):
    return max([float((rgbs[s] > 0.95).all(-1).mean()) for s in used if rgbs[s] is not None]
               or [0.0])


def gallery(task, top, max_tiles, log, tiles=None):
    torch.manual_seed(0)
    T = TASKS[task]
    ds = Paired(T, "test")
    raw_ds = T.open("test", {"S2": All()})
    col = Collate(T)
    idx = (np.array([ds.ds.index_of(t) for t in tiles]) if tiles else
           np.linspace(0, len(ds) - 1, min(max_tiles, len(ds))).round().astype(int))
    dl = DataLoader(Subset(ds, idx.tolist()), batch_size=16, num_workers=8, collate_fn=col)
    b0 = col([ds[0]])
    run = run_of(task)
    model, selector, cfg = build(run, (b0.ms, b0.ss))
    cp = cfg.select.crop_px
    stats, i0 = [], 0
    for bi, batch in enumerate(dl):
        for j, r in enumerate(passes(model, selector, task, batch, cp)):
            r["id"] = ds.ds.sample_id(int(idx[i0 + j]))
            stats.append(r)
        i0 += batch.target.shape[0]
        if bi % 25 == 0:
            print(f"{task}: batch {bi}/{len(dl)}", flush=True)
    d = OUT / task
    d.mkdir(parents=True, exist_ok=True)
    keep = ("id", "labelled", "picked", "rho", "mixed", "saved", "gain", "better", "worse", "nodata")
    if not tiles:
        torch.save({"run": run, "rows": [{k: r[k] for k in keep} for r in stats]},
                   d / f"scan_{task}.pt")
    cand = (stats if tiles else            # --tiles: draw these, in the order given
            sorted((r for r in stats if qualifies(r) and r["better"] >= 2 * max(r["worse"], 1)),
                   key=lambda r: -r["gain"]))
    log.write(f"== {task} ({run}) min_rho {MIN_RHO} max_white {MAX_WHITE}: {len(stats)} tiles scanned, {sum(map(qualifies, stats))} "
              f"qualify, {len(cand)} with improved >= 2x worsened\n")
    drawn = []
    for r in cand:
        if len(drawn) == top:
            break
        rgbs = rgb_seasons(task, r["id"], ds, raw_ds)
        used = [s for s in range(len(rgbs)) if bool(r["used"][s])]
        w = white_share(rgbs, used)
        if w > MAX_WHITE and not tiles:
            continue
        names = season_names(r, len(rgbs))
        path = d / f"{len(drawn) + 1}_{r['id'].replace('@', '_')}"
        render(task, r, rgbs, names, cp, path)
        drawn.append(r["id"])
        share = {names[s]: round(float((r["chosen"] == s).sum()) / max(int((r["chosen"] >= 0).sum()), 1), 2)
                 for s in used}
        log.write(f"{len(drawn)} {r['id']:16s} gain {r['gain']:+.3f} ({'acc' if T.kind == 'classification' else 'rel. RMSE'}) "
                  f"better/worse {r['better']}/{r['worse']} rho {r['rho']:.2f} picked {r['picked']:.2f} "
                  f"saved {r['saved']:.2f} picks per season {json.dumps(share, ensure_ascii=False)}\n")
        log.flush()
    print(f"{task}: drew {drawn}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=["pastis", "planteur", "biomassters", "yieldsat_raw"])
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--max_tiles", type=int, default=4000, help="evenly spaced test tiles per task")
    ap.add_argument("--min_rho", type=float, default=0.3,
                    help="window uncertainty vs loss Spearman (YieldSAT: relax, its per-tile rho ~0)")
    ap.add_argument("--max_white", type=float, default=0.10, help="washed-out share per season")
    ap.add_argument("--tiles", nargs="+", help="redraw these tiles of one task (no scan, no filter)")
    a = ap.parse_args()
    global MIN_RHO, MAX_WHITE
    MIN_RHO, MAX_WHITE = a.min_rho, a.max_white
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "ranking.txt", "a") as log:
        for t in a.tasks:
            gallery(t, len(a.tiles) if a.tiles else a.top, a.max_tiles, log, a.tiles)


if __name__ == "__main__":
    main()
