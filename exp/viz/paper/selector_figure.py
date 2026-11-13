"""Paper material, selector figure: why entropy (where) and readout attention (when) pick the right
crops, and what the second pass does there, on one PASTIS test tile from the method figure's run
(exp.viz.paper.method_scan RUNS; tile chosen with exp.viz.paper.selector_scan --rank mixed):

            label        | Oct-Dec .. Jul-Sep         | S_LR T_season loss    || MiSTR prediction
            S_LR T_season | each season token's own   | S_LR T_season entropy || MiSTR accuracy change
            prediction   | loss per window            |                       ||
    (top: the label, the season composites (S2 median); bottom: what the crop-free pass predicts and
    each season's own loss; striped: the selected windows, in a season panel the windows that chose
    that season)

    source env_setup/env_olmo.sh && python -m exp.viz.paper.selector_figure \\
        [--setup s8m4_qs0.5] [--tile 40304@r64c0]

Writes the assembled figure (titles, colour bars, stripe legend) to figures/paper/07_MiSTR-sample.pdf
for the paper tile (PAPER), else to figures/paper/selector/<setup>/<tile>/selector_2row.png; that
folder also gets single/ (every panel alone, for hand assembly) and info.json.
S2 images are MEDIAN composites of the raw acquisitions, for display only: the model reads the
dataset's MEAN composites. Losses: per-pixel cross-entropy, void pixels grey; the loss panels share
one colour scale. A season's own loss is the cross-entropy of its season token's own head map
(selectors.season_maps), averaged over each crop window. Accuracy change per pixel: fixed (the crop-free
prediction wrong, MiSTR's right), broken (the reverse), unchanged.
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.viz.paper.method_parts import median_composites, s2_stretch  # noqa: E402
from exp.viz.paper.method_scan import RUNS, build  # noqa: E402
from manyup.data.temporal import All  # noqa: E402
from manyup.mistr.data_cpu import Collate, Paired  # noqa: E402
from manyup.mistr.selection import CoarsePass, season_maps, spatial_uncertainty  # noqa: E402

OUT = "figures/paper/selector"
PAPER = ("s8m4_qs0.5", "40304@r64c0")   # the tile in the paper (figures/paper/07_MiSTR-sample.pdf)
SEASONS = ("Oct–Dec", "Jan–Mar", "Apr–Jun", "Jul–Sep")
VOID = (0.82, 0.82, 0.82)
SEL = "#00e5ff"                     # selected windows: outlined, with stripes of the same colour
SEL_STRIPE = (0.0, 0.898, 1.0, 0.6)
FIXED, BROKEN = (0.13, 0.4, 0.67), (0.8, 0.2, 0.15)     # accuracy change: wrong -> right / reverse
LR = r"$S_{\mathrm{LR}}T_{\mathrm{season}}$"


@torch.no_grad()
def compute(model, selector, batch, cp):
    ctx = CoarsePass.from_batch(model, batch)
    sel = selector(ctx)
    plan = sel.plan[0]
    out = model(batch.ms, batch.ss, batch.season, batch.present, sel.plan, None, None,
                ctx.coarse_tokens, ctx.coarse_cache)                        # the second pass, as at inference
    out0 = ctx.out0
    tgt = batch.target.cuda().long()[0]
    ok = tgt >= 0
    NS = ctx.NS
    loss = F.cross_entropy(out0.prediction.float(), tgt.clamp(min=0)[None], reduction="none")[0]
    loss1 = F.cross_entropy(out.prediction.float(), tgt.clamp(min=0)[None], reduction="none")[0]
    acc = lambda lg: float(((lg[0].argmax(0) == tgt) & ok).float().sum() / ok.float().sum())  # noqa: E731
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sm = season_maps(model, out0.coarse_features).float()                              # (NS, C, H, W)
    loss_s = F.cross_entropy(sm, tgt.clamp(min=0)[None].expand(NS, -1, -1), reduction="none")
    # per crop window: mean over its labelled pixels (NaN where it has none)
    lab = F.avg_pool2d(ok.float()[None, None], cp)[0, 0]
    win_s = F.avg_pool2d((loss_s * ok)[:, None], cp)[:, 0] / lab.clamp(min=1e-6)
    win_s = win_s.masked_fill(lab[None] < 0.25, float("nan"))
    g = 64 // cp
    chosen = torch.full((g, g), -1, dtype=torch.long, device=tgt.device)       # season per window
    chosen[plan.py // cp, plan.px // cp] = ctx.season[0, plan.t]
    months = (F.one_hot(ctx.season.clamp(min=0), NS).float() * ctx.valid.float()[..., None]).sum(1)
    a = model.readout0._score(out0.coarse_features.float()) + months.clamp(min=1).log()[:, :, None, None]
    w = a.masked_fill((months == 0)[:, :, None, None], float("-inf")).softmax(1)[0]
    return dict(pred=out0.prediction[0].argmax(0).cpu().numpy(), target=tgt.cpu().numpy(),
                loss=torch.where(ok, loss, torch.nan).cpu().numpy(),
                pred1=out.prediction[0].argmax(0).cpu().numpy(),
                loss1=torch.where(ok, loss1, torch.nan).cpu().numpy(),
                acc0=acc(out0.prediction), acc1=acc(out.prediction),
                ent=spatial_uncertainty(ctx)[0].float().cpu().numpy(),
                win_s=win_s.cpu().numpy(), chosen=chosen.cpu().numpy(),
                attn=w.float().cpu().numpy(), crops=len(plan))


def stripes(ax, mask, lw=0.9):
    """The selected windows of a boolean window mask (g x g) on a 64 px panel: diagonal stripes
    over each window (the hatch is laid in display space, so neighbouring windows join into one
    striped region) and the region's outer edges, both in SEL."""
    g = mask.shape[0]
    c = 64 / g
    for y, x in zip(*np.nonzero(mask)):
        ax.add_patch(Rectangle((x * c - 0.5, y * c - 0.5), c, c, fill=False, hatch="////",
                               edgecolor=SEL_STRIPE, linewidth=0))
        for dy, dx, seg in ((-1, 0, ([x, x + 1], [y, y])), (1, 0, ([x, x + 1], [y + 1, y + 1])),
                            (0, -1, ([x, x], [y, y + 1])), (0, 1, ([x + 1, x + 1], [y, y + 1]))):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < g and 0 <= xx < g and mask[yy, xx]):
                ax.plot(np.array(seg[0]) * c - 0.5, np.array(seg[1]) * c - 0.5, color=SEL,
                        lw=lw, solid_capstyle="butt")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setup", default="s8m4_qs0.5", choices=tuple(RUNS))
    ap.add_argument("--tile", default="40304@r64c0")
    a = ap.parse_args()
    torch.manual_seed(0)
    task = TASKS["pastis"]
    ds = Paired(task, "test")
    raw_ds = task.open("test", {"S2": All()})
    b0 = Collate(task)([ds[0]])
    model, selector, cfg = build(RUNS[a.setup], (b0.ms, b0.ss))
    cp = cfg.select.crop_px
    item = ds[ds.ds.index_of(a.tile)]
    r = compute(model, selector, Collate(task)([item]), cp)
    months, seasons = item
    raw = raw_ds[raw_ds.index_of(a.tile)].modalities["S2"]
    s2m = median_composites(raw, months.modalities["S2"].time, months.modalities["S2"].data.float())
    s2s = median_composites(raw, seasons.modalities["S2"].time, seasons.modalities["S2"].data.float())
    rgb = s2_stretch(s2m)

    tab = plt.get_cmap("tab20").colors
    pal = np.array([(0, 0, 0)] + [tab[i] for i in range(1, 19)] + [VOID])
    lab = lambda v: pal[np.where(v < 0, 19, v)]                                 # noqa: E731
    vmax = float(np.nanpercentile(np.concatenate([r["loss"].ravel(), r["win_s"].ravel()]), 98))
    lcmap = plt.get_cmap("magma").copy()
    lcmap.set_bad(VOID)
    # accuracy change per pixel: fixed (wrong -> right), broken (right -> wrong), unchanged
    okp = r["target"] >= 0
    right0, right1 = (r["pred"] == r["target"]) & okp, (r["pred1"] == r["target"]) & okp
    change_rgb = np.ones(r["target"].shape + (3,))
    change_rgb[~okp] = VOID
    change_rgb[right1 & ~right0] = FIXED
    change_rgb[right0 & ~right1] = BROKEN
    picked = r["chosen"] >= 0
    NS = len(SEASONS)

    d = pathlib.Path(f"{OUT}/{a.setup}/{a.tile.replace('@', '_')}")
    one = d / "single"
    one.mkdir(parents=True, exist_ok=True)
    for f in ("final_pred.png", "final_loss.png", "mistr_loss_change.png"):   # (earlier versions)
        (one / f).unlink(missing_ok=True)

    def img(ax, x, **kw):
        ax.imshow(x, interpolation="nearest", **kw)

    panels = {"label": (lambda ax: img(ax, lab(r["target"])), "label"),
              "lr_pred": (lambda ax: img(ax, lab(r["pred"])),
                          LR + " attention-\npooled prediction")}
    for s in range(NS):
        panels[f"input_{s}"] = (lambda ax, s=s: img(ax, rgb(s2s[s])), f"{SEASONS[s]} input")

        def season_loss(ax, s=s):
            img(ax, np.kron(r["win_s"][s], np.ones((cp, cp))), cmap=lcmap, vmin=0, vmax=vmax)
            stripes(ax, r["chosen"] == s)
        panels[f"season_loss_{s}"] = (season_loss, f"{SEASONS[s]} token loss")

    def lrloss(ax):
        img(ax, r["loss"], cmap=lcmap, vmin=0, vmax=vmax)
        stripes(ax, picked)
    panels["lr_loss"] = (lrloss, LR + " loss")

    def ent(ax):
        img(ax, r["ent"], cmap="viridis")
        stripes(ax, picked)
    panels["entropy"] = (ent, LR + " entropy")
    panels["mistr_pred"] = (lambda ax: img(ax, lab(r["pred1"])), "MiSTR prediction")

    def change(ax):
        img(ax, change_rgb)
        stripes(ax, picked)
    panels["mistr_acc_change"] = (change, "MiSTR accuracy change")

    for name, (draw, _) in panels.items():               # every panel alone, 512 px
        fig = plt.figure(figsize=(4, 4), dpi=128)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        draw(ax)
        fig.savefig(one / f"{name}.png")
        plt.close(fig)

    cols = [("label", "lr_pred")] + [(f"input_{s}", f"season_loss_{s}") for s in range(NS)] \
        + [("lr_loss", "entropy"), ("mistr_pred", "mistr_acc_change")]
    with plt.rc_context({"font.family": "serif", "font.serif": ["Liberation Serif", "Times"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7,
                         "hatch.linewidth": 0.6}):
        fig = plt.figure(figsize=(8.4, 3.1))
        # seven panel columns, a narrow gap before the MiSTR column for the divider
        gs = fig.add_gridspec(2, 8, width_ratios=[1] * 6 + [0.12, 1], left=0.01, right=0.99,
                              top=0.9, bottom=0.2, wspace=0.06, hspace=0.32)
        axs = {}
        for j, (top, bot) in enumerate(cols):
            c = j if j < 6 else 7
            for i, name in enumerate((top, bot)):
                ax = fig.add_subplot(gs[i, c])
                panels[name][0](ax)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(panels[name][1], fontsize=6.5, pad=2, linespacing=0.95)
                axs[name] = ax
        # the divider between the analysis and MiSTR's result
        x0 = axs["lr_loss"].get_position().x1
        x1 = axs["mistr_pred"].get_position().x0
        fig.add_artist(plt.Line2D([(x0 + x1) / 2] * 2, [0.06, 0.97], color="0.35", lw=0.8,
                                  transform=fig.transFigure))

        def cbar(cmap, norm, under, label, ticks=None):
            p0, p1 = axs[under[0]].get_position(), axs[under[-1]].get_position()
            cax = fig.add_axes([p0.x0, 0.105, p1.x1 - p0.x0, 0.022])
            cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax,
                              orientation="horizontal", ticks=ticks)
            cb.set_label(label, fontsize=6, labelpad=1.5)
            cax.tick_params(labelsize=5.5, length=2, pad=1)

        cbar(lcmap, plt.Normalize(0, vmax), ["season_loss_0", "season_loss_3"],
             "cross-entropy loss (token losses and " + LR + " loss)")
        cbar(plt.get_cmap("viridis"), plt.Normalize(np.nanmin(r["ent"]), np.nanmax(r["ent"])),
             ["entropy"], "entropy")
        p = axs["mistr_acc_change"].get_position()
        fig.legend([Patch(facecolor=FIXED), Patch(facecolor=BROKEN),
                    Patch(facecolor="white", edgecolor="0.6", linewidth=0.5)],
                   [f"fixed (wrong → right): {int((right1 & ~right0).sum())} px",
                    f"broken (right → wrong): {int((right0 & ~right1).sum())} px", "unchanged"],
                   loc="upper left", bbox_to_anchor=(p.x0 - 0.005, 0.16), frameon=False,
                   fontsize=5.5, handlelength=1.2, handleheight=1.0, borderaxespad=0,
                   labelspacing=0.3)
        # the stripe legend, under the first column
        h = Patch(facecolor="0.15", edgecolor=SEL, hatch="////", linewidth=0.9)
        p = axs["lr_pred"].get_position()
        fig.legend([h], ["selected window\n(token loss: windows\nthat chose this season)"],
                   loc="upper left", bbox_to_anchor=(p.x0 - 0.005, 0.16), frameon=False,
                   fontsize=5.5, handlelength=1.6, handleheight=1.6, borderaxespad=0)
        if (a.setup, a.tile) == PAPER:        # the paper's tile -> its Overleaf name, pdf
            fig.savefig("figures/paper/07_MiSTR-sample.pdf", bbox_inches="tight", pad_inches=0.02)
        else:                                 # any other tile: for looking at, png
            fig.savefig(d / "selector_2row.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    px_picked = np.kron(picked, np.ones((cp, cp))) > 0
    with np.errstate(all="ignore"):
        info = {"tile": a.tile, "run": RUNS[a.setup], "crops": r["crops"],
                "windows_picked": int(picked.sum()), "windows": int(picked.size),
                "picked_per_season": {SEASONS[s]: int((r["chosen"] == s).sum()) for s in range(NS)},
                "mean_attention": {SEASONS[s]: round(float(r["attn"][s].mean()), 3) for s in range(NS)},
                "season_loss_mean": {SEASONS[s]: round(float(np.nanmean(r["win_s"][s])), 3)
                                     for s in range(NS)},
                "lr_loss_mean_picked_vs_not": [round(float(np.nanmean(r["loss"][px_picked])), 3),
                                               round(float(np.nanmean(r["loss"][~px_picked])), 3)],
                "labelled_share_picked_vs_not": [round(float(np.isfinite(r["loss"][px_picked]).mean()), 3),
                                                 round(float(np.isfinite(r["loss"][~px_picked]).mean()), 3)],
                "mistr_loss_mean_picked_vs_not": [round(float(np.nanmean(r["loss1"][px_picked])), 3),
                                                  round(float(np.nanmean(r["loss1"][~px_picked])), 3)],
                "pixel_acc_lr_vs_mistr": [round(r["acc0"], 4), round(r["acc1"], 4)],
                "pixels_fixed_broken": [int((right1 & ~right0).sum()), int((right0 & ~right1).sum())],
                "pixels_fixed_broken_outside_selection": [int((right1 & ~right0 & ~px_picked).sum()),
                                                          int((right0 & ~right1 & ~px_picked).sum())],
                "loss_scale_max": round(vmax, 3),
                "s2": "median composites of the raw acquisitions (display only)"}
    (d / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
