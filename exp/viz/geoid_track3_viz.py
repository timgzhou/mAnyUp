"""3-class flood tracking (exp.geoidchange.tiletrack classes=3): fixed-resolution predictions on the dense and the
monthly series of the same test crops, with the per-pass labels each series uses.

Per crop, two blocks (columns = 8 passes, the GEOID-Flood labelled date at position 4):
  dense series   -- raw S1 VV, the per-pass training labels (radar pseudo-labels: permanent water every pass,
                    CEMS flood px tracked by the VV-change rule, the GEOID-Flood label on its date), predictions
  monthly series -- raw S1 VV, labels (GEOID-Flood label on its date; elsewhere permanent water, else dry), predictions
Colours: white dry, teal permanent water, blue flood, grey unlabelled / ignored. 3-class mIoU vs the GEOID-Flood
label is printed above each prediction on the labelled date.

    python -m exp.viz.geoid_track3_viz [n_show=6 models=trk3_fix64_s0,trk3_fix32_s0 out=<folder> dense_labels=pseudo|geoid
                                       series=both|dense pick=spread|random seed=0 recs=<key>_q<quad>,... grid=0|1]  (row labels: tokens this crop's series used)
    (a crop model: models=...,dry_trkM_64c32_tjoint_s0@0.125@joint; orange boxes = its crops at that pass)
      -> figures/geoidchange/<out>/<event key>_q<quadrant>.png
"""
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from exp.geoidchange.tiletrack import EventTrack, MonthlyTrack, Track, biou_counts, collate, batch_targets  # noqa: E402

CK = "checkpoints/geoidchange"
GRID = False                                         # main(grid=1): draw each model's token grid
T, KP = 8, 4
CMAP = ListedColormap(["#d4d4d0", "#f7f7f5", "#5cc8b8", "#2a78d6"])               # -1, dry, permanent, flood
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 8})


def miou(p, y):
    ok = y >= 0
    out = []
    for c in range(3):
        u = (((p == c) | (y == c)) & ok).sum()
        if u:
            out.append(((p == c) & (y == c) & ok).sum() / u)
    return float(np.mean(out))


def mbiou(p, y):
    i, u = biou_counts(torch.as_tensor(p)[None], torch.as_tensor(y)[None], 3)
    return float(np.mean([a / b for a, b in zip(i, u) if b > 0]))


def spec(m):
    """'<ckpt>' (fixed: ..fixPS..) or '<ckpt>@q@sel' (crop model: ..LRcCP..) -> (ckpt, lr_ps, crop, q, sel)."""
    name, *rest = m.split("@")
    if "fix" in name:
        return name, int(name.split("fix")[1].split("_")[0]), 32, 0.0, "joint"
    tag = [t for t in name.split("_") if "c" in t and t.split("c")[0].isdigit()][0]
    lr, cp = (int(v) for v in tag.split("c"))
    return name, lr, cp, float(rest[0]) if rest else 0.125, rest[1] if len(rest) > 1 else "joint"


def label_of(m):
    name, lr, cp, q, sel = spec(m)
    if q <= 0:
        return f"fixed $S_{{{lr}}}$"
    return f"MiSTR $S_{{{lr}}}$ & $S_{{{cp}}}$\n({q:.1%} selected)"


@torch.no_grad()
def run(models, ds, idx):
    items = [ds[i] for i in idx]
    s, d, v, post, y, _, rd, last = collate(items)
    yt = batch_targets(last, y, post, v, ds).cpu().numpy()
    preds, boxes, toks = {}, {}, {}
    for m in models:
        name, lr, cp, q, sel = spec(m)
        net = EventTrack(lr, cp, "cat", 3).cuda().eval()
        net.load_state_dict(torch.load(f"{CK}/{name}.pt", map_location="cuda"))
        net.q_unit = "total"
        out, _, info = net(s, d, v, post, sel, q)
        lr_tok = v.sum(1).numpy() * (512 // lr) ** 2                                  # per sample
        crop_tok = 0 if q <= 0 else np.bincount(info["crop_b"].cpu().numpy(), minlength=len(idx))
        toks[m] = lr_tok + crop_tok
        preds[m] = out.argmax(2).cpu().numpy()                                          # (B, T-1, H, W)
        boxes[m] = None if q <= 0 else {**{k: info[k].cpu().numpy() for k in ("sel_b", "sel_t", "win_y", "win_x")}, "cp": cp}
    return dict(x=np.stack([it[0] for it in items]), y=y.numpy(), yt=yt, post=post.numpy(), rd=rd.numpy(),
                preds=preds, boxes=boxes, toks=toks)


def block(ax, r0, o, b, models, title, geoid_only=False, lab_name="labels used"):
    x, k, rd = o["x"][b], o["post"][b], o["rd"][b]
    for t in range(T):
        ax[r0, t].imshow(x[t, 0], cmap="gray", vmin=-25, vmax=0)
        ax[r0, t].set_title(f"{rd[t]:+.0f} d" + (" (labelled)" if t == k else ""), fontsize=7,
                            color="#c0392b" if t == k else "k", pad=2)
        if t == 0:
            for r in range(1, 2 + len(models)):
                ax[r0 + r, 0].axis("off")
            continue
        if geoid_only and t != k:
            for sp in ax[r0 + 1, t].spines.values():
                sp.set_visible(False)
        else:
            lab = o["y"][b] if geoid_only else o["yt"][b, t - 1]
            ax[r0 + 1, t].imshow(lab + 1, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
        for j, name in enumerate(models):
            a = ax[r0 + 2 + j, t]
            p = o["preds"][name][b, t - 1]
            a.imshow(p + 1, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
            if GRID:                                   # the model's token grid (MiSTR: its coarse grid)
                step = spec(name)[1]
                for g in range(step, p.shape[0], step):
                    a.axhline(g - .5, color="#3d3d3a", lw=0.3, alpha=0.45)
                for g in range(step, p.shape[1], step):
                    a.axvline(g - .5, color="#3d3d3a", lw=0.3, alpha=0.45)
            bx = o["boxes"][name]
            if bx is not None:
                sel = (bx["sel_b"] == b) & (bx["sel_t"] == t)
                for yy, xx in zip(bx["win_y"][sel], bx["win_x"][sel]):
                    a.add_patch(Rectangle((xx - .5, yy - .5), bx["cp"], bx["cp"], fill=False, ec="#e8590c", lw=0.5))
            if t == k:
                a.set_title(f"mIoU {miou(p, o['y'][b]):.2f} | BIoU {mbiou(p, o['y'][b]):.2f}", fontsize=6.5, pad=1.5)
    ax[r0, 0].set_ylabel(f"{title}\nS1 VV (dB)", fontsize=7)
    labels = [lab_name] + [f"{label_of(n)}\n({o['toks'][n][b]:.0f} tok)" for n in models]
    for r, lab in enumerate(labels):
        ax[r0 + 1 + r, 0].text(0.95, 0.5, lab, ha="right", va="center", fontsize=7.5,
                               transform=ax[r0 + 1 + r, 0].transAxes)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    global GRID
    GRID = kw.get("grid", "0") == "1"
    models = kw.get("models", "trk3_fix64_s0,trk3_fix32_s0").split(",")
    dense = Track("test", T, three=True)
    mon = MonthlyTrack("test", T)
    dense.k_post = mon.k_post = KP
    d_of = {r["rec"]: i for i, r in enumerate(dense.recs)
            if min(dense.positions(r, T), key=lambda p: abs(p - KP)) == KP}
    m_of = {r["rec"]: i for i, r in enumerate(mon.recs)
            if min(mon.positions(r, T), key=lambda p: abs(p - KP)) == KP}
    both = sorted(set(d_of) & set(m_of))
    cand = {}
    for rec in both:                                   # flooded crops, one per activation, flood near 20 %
        r = dense.recs[d_of[rec]]
        yl = np.asarray(dense.Y[rec])[::4, ::4]
        f = float((yl == 2).mean())
        a = r["key"].split("-")[0]
        if f > 0.05 and (a not in cand or abs(f - 0.2) < abs(cand[a][0] - 0.2)):
            cand[a] = (f, rec)
    pool = sorted(cand.values())
    n = int(kw.get("n_show", 6))
    recs = [pool[int(j)][1] for j in np.linspace(0, len(pool) - 1, min(n, len(pool)))]
    if kw.get("pick") == "random":                     # random crops with both flood and permanent water
        ok = []
        for rec in both:
            yl = np.asarray(dense.Y[rec])[::4, ::4]
            if (yl == 2).mean() >= 0.05 and (yl == 1).mean() >= 0.02:
                ok.append(rec)
        rng = np.random.default_rng(int(kw.get("seed", 0)))
        recs = list(rng.choice(ok, size=min(n, len(ok)), replace=False))
        print(len(ok), "eligible crops")
    if "recs" in kw:                                   # named crops: recs=<key>_q<quad>,...
        want = kw["recs"].split(",")
        recs = [rec for w in want for rec in both
                if f"{dense.recs[d_of[rec]]['key']}_q{dense.recs[d_of[rec]]['quad']}" == w]
    od = run(models, dense, [d_of[r] for r in recs])
    only_dense = kw.get("series", "both") == "dense"
    om = None if only_dense else run(models, mon, [m_of[r] for r in recs])
    rows = 2 + len(models)
    for b, rec in enumerate(recs):
        nb = 1 if only_dense else 2
        fig, ax = plt.subplots(nb * rows, T, figsize=(T * 1.45, nb * rows * 1.5))
        go = kw.get("dense_labels", "pseudo") == "geoid"
        block(ax, 0, od, b, models, "DENSE series", geoid_only=go,
              lab_name="GEOID-Flood label" if go else "labels used (dense)")
        if not only_dense:
            block(ax, rows, om, b, models, "MONTHLY series", lab_name="labels used (monthly)")
        for a in ax.flat:
            a.set_xticks([]), a.set_yticks([])
        r = dense.recs[d_of[rec]]
        fig.suptitle(f"{r['key']} q{r['quad']} | white dry, teal permanent water, blue flood, grey unlabelled / "
                     f"ignored | mIoU / mean boundary IoU, 3-class vs the GEOID-Flood label on its date", fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.98 if nb == 2 else 0.96))
        out = kw.get("out", "tracking_dense" if only_dense else "tracking_dense_vs_monthly")
        os.makedirs(f"figures/geoidchange/{out}", exist_ok=True)
        path = f"figures/geoidchange/{out}/{r['key']}_q{r['quad']}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(path, r["key"])


if __name__ == "__main__":
    main(sys.argv[1:])
