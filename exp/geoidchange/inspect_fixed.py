"""Why is fixed resolution nearly flat on GEOID (ps32 ~ ps16 ~ ps8)? Inspect the fixed GRD-series
checkpoints (mixseq q=0: checkpoints/geoidchange/grdfix{PS}_s0.pt) on test chips.

  1. pooled flood IoU per patch size, on the same chips
  2. label block ceiling: IoU of the label against its own b x b block-majority copy (a perfect
     predictor that can only paint b-px blocks); and of each model's map block-pooled the same way
  3. errors by distance to the label boundary (<= 2 px, 3-8, > 8 = region-level)
  4. errors shared by every model (no resolution fixes them)
  5. figure: chips x [pre mean VV, post VV, post VH, label, one map per patch size]

    GEOIDCHANGE_ROOT=data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366 \\
        python -m exp.geoidchange.inspect_fixed [n=3000]
-> figures/geoidchange/fixed_res_{chips,summary}.png, results/geoidchange/inspect_fixed.json
"""
import json
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

from exp.geoidchange.harness import OUT, Cfg, Chips, eval_ids, to_sample  # noqa: E402
from exp.geoidchange.mixseq import MixSeq  # noqa: E402
from exp.geoidchange.seqseg import sequence  # noqa: E402

logging.disable(logging.INFO)
CK = "checkpoints/geoidchange/grdfix{}_s0.pt"
FIG = "figures/geoidchange"
PSS = [32, 16, 8, 4]
BLOCKS = [64, 32, 16, 8, 4, 2]


def iou(p, y):
    ok = y >= 0
    tp = ((p == 1) & (y == 1) & ok).sum()
    return tp / max(tp + ((p == 1) & (y == 0) & ok).sum() + ((p == 0) & (y == 1) & ok).sum(), 1)


def block(m, b, ok=None):
    """(N, 64, 64) binary -> b x b block majority (over valid pixels), upsampled back."""
    t = torch.from_numpy(m.astype(np.float32))[:, None]
    w = torch.ones_like(t) if ok is None else torch.from_numpy(ok.astype(np.float32))[:, None]
    s = F.avg_pool2d(t * w, b) / F.avg_pool2d(w, b).clamp(min=1e-6)
    return (F.interpolate(s, scale_factor=b, mode="nearest")[:, 0] > 0.5).numpy().astype(np.int64)


@torch.no_grad()
def predict(net, c, items, bs=32):
    out, prob = [], []
    for k in range(0, len(items), bs):
        part = items[k:k + bs]
        T = max(len(it[2]) for it in part)
        x = np.zeros((len(part), T, 2, 64, 64), np.float32)
        d, v = np.zeros((len(part), T), np.int64), np.zeros((len(part), T), bool)
        for j, (i, a, dd, _) in enumerate(part):
            x[j, :len(dd)], d[j, :len(dd)], v[j, :len(dd)] = a, dd, True
            d[j, len(dd):] = dd[-1]
        post = torch.tensor([len(it[2]) - 1 for it in part])
        m, _, _, _ = net(to_sample(x, d, v), torch.from_numpy(d), torch.from_numpy(v), post,
                         "entropy", 0.0)
        p = m.float().softmax(1)[:, 1].cpu().numpy()
        prob.append(p)
        out.append((p > 0.5).astype(np.int64))
    return np.concatenate(out), np.concatenate(prob)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    n = int(kw.get("n", 3000))
    pss = [p for p in PSS if os.path.exists(CK.format(p))]
    cfg = Cfg(mode="pair", neg_p=0.0, pos="preev", ctx=7, ref="mean", time="days")
    c = Chips("test")
    items = [(i, *s) for i in eval_ids(c, n) if (s := sequence(c, i, cfg)) is not None]
    Y = np.stack([c.label(i) for i, *_ in items])                       # flood 1 / 0 / -1
    Y3 = np.stack([np.asarray(c.Y[i]) for i, *_ in items])
    ok = Y >= 0
    P, PR = {}, {}
    if kw.get("plot_only") == "1":          # redraw the chip figure from the saved predictions
        z = np.load(f"{OUT}/inspect_fixed_preds.npz")
        assert (z["ids"] == np.array([it[0] for it in items])).all()
        P = {ps: z[f"p{ps}"].astype(np.int64) for ps in pss}
        per = {ps: np.array([iou(P[ps][j], Y[j]) if (Y[j] == 1).sum() >= 20 else np.nan
                             for j in range(len(Y))]) for ps in pss}
        chip_figure(c, items, P, Y, Y3, per, pss)
        return
    for ps in pss:
        net = MixSeq(ps, 8).cuda()
        net.load_state_dict(torch.load(CK.format(ps), map_location="cuda"))
        net.eval()
        P[ps], PR[ps] = predict(net, c, items)
        print(f"ps{ps}: IoU {iou(P[ps], Y):.4f}", flush=True)
        del net
        torch.cuda.empty_cache()
    res = {"chips": len(items), "pss": pss,
           "iou": {ps: round(float(iou(P[ps], Y)), 4) for ps in pss}}
    # 2. block ceilings: the label's own, and each model's map block-pooled
    res["label_block_ceiling"] = {b: round(float(iou(block(Y == 1, b, ok), Y)), 4) for b in BLOCKS}
    res["model_block_pooled"] = {ps: {b: round(float(iou(block(P[ps], b), Y)), 4) for b in BLOCKS}
                                 for ps in pss}
    # 3. errors by distance to the label boundary
    dist = np.stack([np.where(y == 1, distance_transform_edt(y == 1), distance_transform_edt(y != 1))
                     for y in Y])
    bins = [(0, 2), (2, 8), (8, 999)]
    res["errors_by_boundary_dist"] = {}
    for ps in pss:
        e = (P[ps] != Y) & ok
        fp, fn = e & (P[ps] == 1), e & (P[ps] == 0)
        res["errors_by_boundary_dist"][ps] = {
            f"{lo}-{hi}px": {"fp": int((fp & (dist > lo) & (dist <= hi)).sum()),
                             "fn": int((fn & (dist > lo) & (dist <= hi)).sum())} for lo, hi in bins}
    # 4. errors every model makes; per-chip IoU spread
    allerr = np.ones_like(ok)
    for ps in pss:
        allerr &= (P[ps] != Y) & ok
    best = pss[-1]
    res["shared_error_share_of_finest"] = round(float(allerr.sum() / max(((P[best] != Y) & ok).sum(), 1)), 4)
    res["px_flood_frac"] = round(float((Y == 1).sum() / ok.sum()), 4)
    res["label_pos_ok"] = {"perm_water_frac": round(float((Y3 == 1).sum() / ok.sum()), 4)}
    # agreement between the coarsest and finest maps (pixels where they differ)
    res["pred_disagree_coarse_fine"] = round(float(((P[pss[0]] != P[best]) & ok).mean()), 4)
    # how blocky are the maps? pixels whose value differs from their token-block majority
    res["within_token_detail"] = {ps: round(float((P[ps] != block(P[ps], ps)).mean()), 4) for ps in pss}
    per = {ps: np.array([iou(P[ps][j], Y[j]) if (Y[j] == 1).sum() >= 20 else np.nan
                         for j in range(len(Y))]) for ps in pss}
    os.makedirs(FIG, exist_ok=True)
    json.dump(res, open(f"{OUT}/inspect_fixed.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

    # ---- summary figure
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    xs = np.arange(len(pss))
    ax[0].bar(xs, [res["iou"][ps] for ps in pss], color="#4c72b0")
    for b, col in [(32, "#c44e52"), (16, "#dd8452"), (8, "#55a868")]:
        ax[0].axhline(res["label_block_ceiling"][b], ls="--", color=col, lw=1, label=f"label as {b}-px blocks")
    ax[0].set_xticks(xs, [f"ps{p}" for p in pss]); ax[0].set_ylim(0, 1); ax[0].set_ylabel("flood IoU (test)")
    ax[0].set_title("model IoU vs. a perfect blocky predictor"); ax[0].legend(fontsize=8)
    ax[1].plot(BLOCKS, [res["label_block_ceiling"][b] for b in BLOCKS], "k-o", label="label itself")
    for ps in pss:
        ax[1].plot(BLOCKS, [res["model_block_pooled"][ps][b] for b in BLOCKS], "-o", ms=3, label=f"ps{ps} map")
    ax[1].set_xscale("log", base=2); ax[1].invert_xaxis(); ax[1].set_xlabel("block size (px)")
    ax[1].set_ylabel("IoU vs label"); ax[1].set_title("maps / label block-pooled"); ax[1].legend(fontsize=8)
    w = 0.25
    for k, (lo, hi) in enumerate(bins):
        key = f"{lo}-{hi}px"
        tot = [sum(res["errors_by_boundary_dist"][ps][key].values()) / ok.sum() for ps in pss]
        ax[2].bar(xs + (k - 1) * w, tot, w, label=f"{lo}-{hi} px from boundary" if hi < 999 else f"> {lo} px (region)")
    ax[2].set_xticks(xs, [f"ps{p}" for p in pss]); ax[2].set_ylabel("error pixels / labelled pixels")
    ax[2].set_title("where the errors are"); ax[2].legend(fontsize=8)
    a, b_ = per[pss[0]], per[best]
    m = np.isfinite(a) & np.isfinite(b_)
    ax[3].scatter(a[m], b_[m], s=4, alpha=.4)
    ax[3].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[3].set_xlabel(f"per-chip IoU ps{pss[0]}"); ax[3].set_ylabel(f"per-chip IoU ps{best}")
    ax[3].set_title(f"per chip (>= 20 flood px), n={m.sum()}")
    fig.tight_layout(); fig.savefig(f"{FIG}/fixed_res_summary.png", dpi=130); plt.close(fig)

    np.savez_compressed(f"{OUT}/inspect_fixed_preds.npz", ids=np.array([it[0] for it in items]),
                        **{f"p{ps}": P[ps].astype(np.uint8) for ps in pss})
    chip_figure(c, items, P, Y, Y3, per, pss)


# label classes and prediction outcomes (colour-blind-safe-ish; FP / FN distinct in hue + lightness)
LAB = {"dry land": (0.93, 0.93, 0.90), "permanent water": (0.13, 0.30, 0.65),
       "flood": (0.30, 0.80, 0.95), "unlabelled": (0.62, 0.62, 0.62)}
OUTC = {"correct: no flood": (0.96, 0.96, 0.96), "correct: flood (TP)": (0.15, 0.62, 0.25),
        "false alarm (FP)": (0.85, 0.15, 0.15), "missed flood (FN)": (0.98, 0.65, 0.10),
        "unlabelled": (0.62, 0.62, 0.62)}


def chip_figure(c, items, P, Y, Y3, per, pss):
    """Rows = chips; columns = 3 inputs | label | one prediction map per patch size."""
    from matplotlib.patches import Patch
    best, coarse = pss[-1], pss[0]
    a, b_ = per[coarse], per[best]
    m = np.isfinite(a) & np.isfinite(b_)
    rng = np.random.default_rng(0)
    valid = np.nonzero(m)[0]
    pick = list(rng.choice(valid, 4, replace=False)) + list(valid[np.argsort(-(b_ - a)[valid])][:3]) \
        + list(valid[np.argsort(b_[valid])][:3])
    tags = ["random"] * 4 + [f"ps{best} >> ps{coarse}"] * 3 + ["worst for all"] * 3
    cols = 4 + len(pss)
    fig = plt.figure(figsize=(2.0 * cols + 0.9, 2.05 * len(pick) + 1.9))
    gs = fig.add_gridspec(len(pick), cols + 2, width_ratios=[1, 1, 1, 0.12, 1, 0.12] + [1] * len(pss),
                          left=0.07, right=0.995, top=1 - 0.95 / (2.05 * len(pick) + 1.9),
                          bottom=0.95 / (2.05 * len(pick) + 1.9), wspace=0.04, hspace=0.18)
    colx = [0, 1, 2, 4] + [6 + k for k in range(len(pss))]
    heads = ["pre-event mean VV", "post VV", "post VH", "LABEL"] + [f"PREDICTION ps{ps}" for ps in pss]
    for r, (j, tag) in enumerate(zip(pick, tags)):
        i, x, dd, npre = items[j]
        axs = [fig.add_subplot(gs[r, k]) for k in colx]
        for k, im in enumerate([x[:-1, 0].mean(0), x[-1, 0], x[-1, 1]]):
            lo, hi = np.percentile(im, [2, 98])
            axs[k].imshow(im, cmap="gray", vmin=lo, vmax=hi)
        lab = np.zeros((64, 64, 3))
        lab[:] = LAB["dry land"]
        lab[Y3[j] == 1] = LAB["permanent water"]
        lab[Y3[j] == 2] = LAB["flood"]
        lab[Y3[j] == 255] = LAB["unlabelled"]
        axs[3].imshow(lab)
        for k, ps in enumerate(pss):
            p, y = P[ps][j], Y[j]
            e = np.zeros((64, 64, 3))
            e[:] = OUTC["correct: no flood"]
            e[(p == 1) & (y == 1)] = OUTC["correct: flood (TP)"]
            e[(p == 1) & (y == 0)] = OUTC["false alarm (FP)"]
            e[(p == 0) & (y == 1)] = OUTC["missed flood (FN)"]
            e[y < 0] = OUTC["unlabelled"]
            axs[4 + k].imshow(e)
            axs[4 + k].text(1, 62, f"IoU {per[ps][j]:.2f}", fontsize=7, color="k",
                            bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
        for k, ax in enumerate(axs):
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(heads[k], fontsize=8, fontweight="bold" if k >= 3 else "normal")
        axs[0].set_ylabel(f"{tag}\n{c.recs[i]['chip'][:20]}", fontsize=6.5)
        for ax in axs[3:]:          # frame the label / prediction panels
            for sp in ax.spines.values():
                sp.set_edgecolor("k"); sp.set_linewidth(1.2)
    leg1 = [Patch(fc=v, ec="k", lw=.5, label=k) for k, v in LAB.items()]
    leg2 = [Patch(fc=v, ec="k", lw=.5, label=k) for k, v in OUTC.items()]
    fig.legend(handles=leg1, loc="upper left", bbox_to_anchor=(0.30, 0.995), ncol=4, fontsize=8,
               title="LABEL classes", title_fontsize=8, frameon=False)
    fig.legend(handles=leg2, loc="lower center", bbox_to_anchor=(0.62, 0.0), ncol=5, fontsize=8,
               title="PREDICTION panels: predicted flood map scored against the label (flood vs rest)",
               title_fontsize=8, frameon=False)
    fig.savefig(f"{FIG}/fixed_res_chips.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
