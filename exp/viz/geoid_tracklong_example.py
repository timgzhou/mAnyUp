"""Inspection figure: one LONG GEOID-Flood test series (round L, LongTrack, T passes) with every model's per-pass
3-class prediction -- are the models tracking the flood (appears at the event, recedes after) and the permanent
water (stable), or only the labelled date?

Layout: the T passes in blocks of BLOCK columns. Per block: S1 VV (dB; the labelled date in red), then per model
its prediction per pass (MiSTR: coarse S64 grid, the selected S32 crops in orange). The GEOID-Flood label exists
for ONE date: it is drawn as class outlines on the VV image of that date, and the scores (3-class mIoU, mean
boundary IoU) are printed above each model's map on that date. Every map shows its model's token grid (faint;
MiSTR: the coarse grid). Bottom panel: per pass, the share of the quadrant each model predicts as flood (it should
peak around the event), with the label's flood share on its date (star). Single series: the per-sample budget.
Pass 0 has no prediction (no target there; with ref_n 1 it is the reference). All T passes are model inputs; the
calendar is fake (12 d steps), the real day offsets from the labelled date are printed.

    python -m exp.viz.geoid_tracklong_example [T=32 ref_n=0 seed=0 q=0.25 combo=64c32 n=6 pick=0 k=16
                                               rec=EMSR..._q1 prefix=trkL_T32_r0_ long_root=... tag=...]
      -> figures/geoidchange/tracklong_examples/{tag}_{combo}_s{seed}_{rec}.pdf
"""
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from exp.geoidchange.tiletrack import EventTrack, LongTrack, collate  # noqa: E402
from exp.geoidchange.tiletrack import biou_counts  # noqa: E402
from exp.viz.geoid_track3_viz import CMAP, miou  # noqa: E402


def fbiou(p, y):
    """Flood-class boundary IoU on one map (the round-N headline bIoU)."""
    i, u = biou_counts(torch.as_tensor(p)[None], torch.as_tensor(y)[None], 3)
    return float(i[2] / u[2]) if u[2] > 0 else float("nan")

CK = "checkpoints/geoidchange"
BLOCK = 16
CROP, GRIDC, INK, RED = "#e8590c", "#3d3d3a", "#0b0b0b", "#c0392b"
MODEL_COL = {"fixL": "#8a8984", "mix": "#e8590c", "fixC": "#0b0b0b"}
Q_UNIT = "abs"                         # round O: q_unit=series (q = share of all the series' window slots)
GRID_A, GRID_W = 0.16, 0.15            # token grid: faint, so the prediction stays readable
plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8})


def models(T, R, seed, q, combo="64c32", prefix=None, suffix=""):
    """fixed S_L, MiSTR S_L & S_C, fixed S_C (combo 'LcC'), checkpoints <prefix><name>_s<seed>.pt; suffix '_qr' =
    the budget-range MiSTR (round N method)."""
    b = prefix or f"trkL_T{T}_r{R}_"
    L, C = (int(v) for v in combo.split("c"))
    return [("fixL", f"fixed $S_{{{L}}}$", f"{b}fix{L}_s{seed}", L, C, 0.0),
            ("mix", f"MiSTR $S_{{{L}}}$ & $S_{{{C}}}$ (q {q * 100:.4g} %)", f"{b}{combo}{suffix}_s{seed}", L, C, q),
            ("fixC", f"fixed $S_{{{C}}}$", f"{b}fix{C}_s{seed}", C, C, 0.0)]


BATCH = 1                              # > 1: the series shares a batch-wide crop budget with BATCH - 1 random test
                                       # series (= evaluation / training, budget=batch); only series 0 is drawn


@torch.no_grad()
def run(ms, ds, i, R):
    others = [int(j) for j in np.random.default_rng(i).choice([j for j in range(len(ds)) if j != i], BATCH - 1,
                                                             replace=False)] if BATCH > 1 else []
    s, d, v, post, y, _, rd, _ = collate([ds[i]] + [ds[j] for j in others])
    out = {}
    for key, lab, ck, lr, cp, q in ms:
        net = EventTrack(lr, cp, "self" if R == 0 else "cat", 3).cuda().eval()
        net.load_state_dict(torch.load(f"{CK}/{ck}.pt", map_location="cuda"))
        net.q_unit, net.ref_n = Q_UNIT, R
        net.budget_scope = "batch" if BATCH > 1 else "sample"
        o, _, info = net(s, d, v, post, "joint", q)
        boxes = None
        if q > 0:
            b0 = info["sel_b"].cpu().numpy() == 0                         # series 0's crops only
            boxes = {k: info[k].cpu().numpy()[b0] for k in ("sel_t", "win_y", "win_x")}
        crop0 = int((info["crop_b"] == 0).sum()) if q > 0 and info.get("crop_b") is not None else \
            (info["crops"] if q > 0 else 0)
        toks = int(v[0].sum()) * (512 // lr) ** 2 + crop0
        out[key] = (o.argmax(2)[0].cpu().numpy(), boxes, toks, cp)
        del net
    return out, int(post[0]), y[0].numpy(), rd[0].numpy(), v[0].numpy()


def draw(ds, i, ms, R, path, show=None, title=True):
    """show = (lo, hi): only passes k+lo .. k+hi-1 (one block; the model still sees all T passes)."""
    x = ds[i][0]
    preds, k, y, rd, valid = run(ms, ds, i, R)
    T = len(x)
    if show:
        cols = [t for t in range(k + show[0], k + show[1]) if 0 <= t < T]
        blocks = [cols[b:b + BLOCK] for b in range(0, len(cols), BLOCK)]
    else:
        blocks = [list(range(b, min(b + BLOCK, T))) for b in range(0, T, BLOCK)]
    nrow = 1 + len(ms)
    cw = 0.78
    fig_h = len(blocks) * (nrow * cw + 0.3) + 1.9
    W = max(len(b) for b in blocks)
    fig = plt.figure(figsize=(W * cw + 1.3, fig_h))
    gs = fig.add_gridspec(len(blocks) * (nrow + 1) + 1, W, left=1.3 / (W * cw + 1.3), right=0.995,
                          top=1 - 0.35 / fig_h, bottom=0.45 / fig_h, wspace=0.03, hspace=0.12,
                          height_ratios=sum([[1] * nrow + [0.28] for _ in blocks], []) + [2.6])
    for bi, cols in enumerate(blocks):
        r0 = bi * (nrow + 1)
        for c, t in enumerate(cols):
            a = fig.add_subplot(gs[r0, c])
            a.imshow(x[t, 0], cmap="gray", vmin=-25, vmax=0)
            lab = "labelled date" if t == k else f"{rd[t]:+.0f} d"
            a.set_title(f"{t}: {lab}" if t != k else lab, fontsize=6.5, pad=2, color=RED if t == k else INK,
                        fontweight="bold" if t == k else "normal")
            if t == k:
                for cls, col in ((1, "#5cc8b8"), (2, "#2a78d6")):
                    a.contour((y == cls).astype(float), levels=[0.5], colors=[col], linewidths=0.6)
            if not valid[t]:
                a.text(0.5, 0.5, "invalid", color="w", fontsize=6, ha="center", transform=a.transAxes)
            a.set_xticks([]), a.set_yticks([])
            if c == 0:
                a.set_ylabel("S1 VV", fontsize=7, rotation=0, ha="right", va="center")
            for j, (key, name, ck, lr, cp, q) in enumerate(ms):
                a = fig.add_subplot(gs[r0 + 1 + j, c])
                a.set_xticks([]), a.set_yticks([])
                if c == 0:
                    a.set_ylabel(f"{name}\n{preds[key][2]} tok", fontsize=6.5, rotation=0, ha="right",
                                 va="center")
                if t == 0:
                    for sp in a.spines.values():
                        sp.set_visible(False)
                    if j == 1:
                        a.text(0.5, 0.5, "no prediction" + ("\n(reference)" if R else ""), fontsize=6,
                               color="#8a8984", style="italic", ha="center", va="center", transform=a.transAxes)
                    continue
                p, bx, _, _ = preds[key]
                p = p[t - 1]
                a.imshow(p + 1, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
                for g in range(lr, 512, lr):                    # the model's (coarse) token grid
                    a.axhline(g - .5, color=GRIDC, lw=GRID_W, alpha=GRID_A)
                    a.axvline(g - .5, color=GRIDC, lw=GRID_W, alpha=GRID_A)
                if bx is not None:
                    sel = bx["sel_t"] == t
                    for yy, xx in zip(bx["win_y"][sel], bx["win_x"][sel]):
                        a.add_patch(Rectangle((xx - .5, yy - .5), cp, cp, fill=False, ec=CROP, lw=0.45))
                if t == k:
                    a.text(0.5, 0.02, f"mIoU {miou(p, y):.2f}\nflood bIoU {fbiou(p, y):.2f}", fontsize=5.2, ha="center",
                       va="bottom", linespacing=0.95, transform=a.transAxes, zorder=6,
                       bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    # bottom: each model's predicted flood share per pass (the label exists on its date only: the star)
    a = fig.add_subplot(gs[-1, :])
    ts = np.arange(1, T)
    for key, name, *_ in ms:
        p = preds[key][0]
        a.plot(ts, (p == 2).mean((1, 2)), color=MODEL_COL.get(key, "#0b0b0b"), lw=1.3 if key == "mix" else 1.0, marker="o",
               ms=2.2, label=f"{name}, {preds[key][2]} tok")
    ok = y >= 0
    a.scatter([k], [(y[ok] == 2).mean()], marker="*", s=70, color="#2a78d6", zorder=5,
              label="GEOID-Flood label (its date only)")
    a.axvline(k, color=RED, lw=0.6, ls=":")
    a.set_xlim(-0.5, T - 0.5)
    a.set_xticks(range(T))
    a.set_xticklabels([f"{t}\n{rd[t]:+.0f}" for t in range(T)], fontsize=5.5)
    a.set_xlabel("pass (top) / real days from the labelled date (bottom)", fontsize=7)
    a.set_ylabel("predicted flood\n(share of quadrant)", fontsize=7)
    a.tick_params(labelsize=6)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.grid(True, color="#e6e5e1", lw=0.5)
    h, l = a.get_legend_handles_labels()
    h += [Patch(fc="#f7f7f5", ec="#9a9994", lw=0.5), Patch(fc="#5cc8b8"), Patch(fc="#2a78d6"),
          Patch(fc="none", ec=CROP, lw=0.9)]
    l += ["dry", "permanent water", "flood", f"selected $S_{{{ms[1][4]}}}$ crop"]
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.55, 0.0),
               columnspacing=1.0, handlelength=1.6)
    r = ds.recs[i]
    if title:
        fig.suptitle(f"{r['key']}_q{r['quad']}  (T = {T}, {'no reference' if R == 0 else 'reference = pass 0'}; "
                     f"label outlines on the labelled date's VV)", fontsize=8, y=0.999)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    sc = {key: (round(miou(preds[key][0][k - 1], y), 3), round(fbiou(preds[key][0][k - 1], y), 3)) for key, *_ in ms}
    print(path, sc, flush=True)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    T, R, seed, q = int(kw.get("T", 32)), int(kw.get("ref_n", 0)), int(kw.get("seed", 0)), float(kw.get("q", 0.25))
    if kw.get("long_root"):
        LongTrack.root = kw["long_root"]
    ds = LongTrack("test", T)
    if kw.get("k"):                 # event at a set position
        ds.k_post = int(kw["k"])
    global Q_UNIT, BATCH
    Q_UNIT = kw.get("q_unit", "abs")
    BATCH = int(kw.get("batch", 1))
    ms = models(T, R, seed, q, kw.get("combo", "64c32"), kw.get("prefix"), kw.get("suffix", ""))
    for extra in kw.get("extra", "").split(","):       # extra fixed models, e.g. extra=32 (fixed S32 next to 64c16)
        if extra:
            b = kw.get("prefix") or f"trkL_T{T}_r{R}_"
            ms.append((f"fix{extra}", f"fixed $S_{{{extra}}}$", f"{b}fix{extra}_s{seed}", int(extra), int(extra), 0.0))
    ms = [m for m in ms if os.path.exists(f"{CK}/{m[2]}.pt")]   # e.g. no fixed S16 at T = 32 (out of memory)
    show = tuple(int(v) for v in kw["show"].split(":")) if kw.get("show") else None
    out = kw.get("dir", "figures/geoidchange/tracklong_examples")
    os.makedirs(out, exist_ok=True)
    if "rec" in kw:
        idx = [next(i for i, r in enumerate(ds.recs) if f"{r['key']}_q{r['quad']}" == kw["rec"])]
    else:                           # random series with >= 5 % flood and >= 2 % permanent water, one per event
        rng, idx, seen = np.random.default_rng(int(kw.get("pick", 0))), [], set()
        for i in rng.permutation(len(ds)):
            r = ds.recs[i]
            ev = r["key"].split("-")[0]
            yl = np.asarray(ds.Y[r["rec"]])
            if ev not in seen and (yl == 2).mean() >= .05 and (yl == 1).mean() >= .02:
                idx.append(int(i))
                seen.add(ev)
            if len(idx) == int(kw.get("n", 6)):
                break
    for i in idx:
        r = ds.recs[i]
        draw(ds, i, ms, R, kw.get("out") or f"{out}/{kw.get('tag', f'T{T}_r{R}')}_{kw.get('combo', '64c32')}_s{seed}_"
                                            f"{r['key']}_q{r['quad']}.{kw.get('ext', 'pdf')}", show,
             title=not kw.get("out"))


if __name__ == "__main__":
    main(sys.argv[1:])
