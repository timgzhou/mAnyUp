"""Flood tracking (exp.geoidchange.tiletrack): per-pass predictions of a few test crops.

Rows per crop (columns = the 8 passes, the GEOID-Flood labelled scene at position 4): the GEOID-Flood label
(only on its own date), raw S1 VV (dB, -25..0), fixed causal ps32 and ps64, the 64c32 model's coarse ps64 map alone (default trkT_64c32_q0.25_tjoint, crops at q = 12.5% of all slots), the
same model with joint / wet / spatial-entropy crops (green boxes = crops at that pass).
Predicted flood in blue on every date; the labelled date also shows the crop's mIoU against the label.

    python -m exp.viz.geoid_tiletrack_viz [n_show=6 ckpt=... q=0.125 q_unit=total tag=]  -> figures/geoidchange/tiletrack_pred{tag}_{i}.png
"""
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from exp.geoidchange.tiletrack import EventTrack, Track, collate  # noqa: E402

CK = "checkpoints/geoidchange"
T, KP, CP = 8, 4, 32
LAB = ListedColormap(["#dcdcd8", "#f7f7f5", "#2a78d6"])                         # unlabelled, 0, 1
PRED = ListedColormap(["#f7f7f5", "#2a78d6"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 8})


def miou(p, y):
    ok = y >= 0
    out = []
    for c, pc in ((1, p), (0, ~p)):
        u = ((pc | (y == c)) & ok).sum()
        out.append((pc & (y == c) & ok).sum() / u if u else np.nan)
    return np.nanmean(out)


@torch.no_grad()
def predict(items, ck, q, unit):
    s, d, v, post, y, _, rd, yt = collate(items)
    fx = EventTrack(32, 32, "diff").cuda().eval()
    fx.load_state_dict(torch.load(f"{CK}/trk_fix32_s0.pt", map_location="cuda"))
    mx = EventTrack(64, 32, "diff").cuda().eval()
    mx.load_state_dict(torch.load(f"{CK}/{ck}", map_location="cuda"))
    mx.q_unit = unit
    f6 = EventTrack(64, 32, "diff").cuda().eval()
    f6.load_state_dict(torch.load(f"{CK}/trk_fix64_s0.pt", map_location="cuda"))
    out = {"fixed ps32\n(2047 tok)": (fx(s, d, v, post, "joint", 0)[0], None),
           "fixed ps64\n(512 tok)": (f6(s, d, v, post, "joint", 0)[0], None)}
    o, m, info = mx(s, d, v, post, "joint", q)
    tok = info["lr_tokens"] / len(items) + info["crops"] / len(items)
    out["64c32 coarse\nps64 only (512)"] = (m, None)
    out[f"64c32 + joint\ncrops ({tok:.0f})"] = (o, info)
    for sel in ("wet", "spatial"):
        o2, _, info2 = mx(s, d, v, post, sel, q)
        tok = info2["lr_tokens"] / len(items) + info2["crops"] / len(items)
        out[f"64c32 + {sel}\ncrops ({tok:.0f})"] = (o2, info2)
    res = {}
    for k, (mm, inf) in out.items():
        res[k] = ((mm.argmax(2) == 1).cpu().numpy(),
                  None if inf is None else {n: inf[n].cpu().numpy() for n in ("sel_b", "sel_t", "win_y", "win_x")})
    return res, yt.numpy(), y.numpy(), rd.numpy(), post.numpy()


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    ds = Track("test", T)
    ds.k_post = KP
    cand = []
    for i, r in enumerate(ds.recs):
        if min(ds.positions(r, T), key=lambda p: abs(p - KP)) != KP:
            continue
        yl = np.asarray(ds.Y[r["rec"]])[::4, ::4]
        f = float((yl == 2).mean())
        if f > 0.05:
            cand.append((f, i, r["key"].split("-")[0]))
    best = {}
    for f, i, a in cand:
        if a not in best or abs(f - 0.2) < abs(best[a][0] - 0.2):
            best[a] = (f, i)
    pool = sorted(best.values())
    n = int(kw.get("n_show", 6))
    idx = [pool[int(j)][1] for j in np.linspace(0, len(pool) - 1, n)]
    items = [ds[i] for i in idx]
    torch.manual_seed(0)
    ck = kw.get("ckpt", "trkT_64c32_q0.25_tjoint_s0.pt")
    q, unit = float(kw.get("q", 0.125)), kw.get("q_unit", "total")
    res, yt, y, rd, post = predict(items, ck, q, unit)
    rows = list(res)
    for b, i in enumerate(idx):
        x = items[b][0]
        fig, ax = plt.subplots(2 + len(rows), T, figsize=(T * 1.5, (2 + len(rows)) * 1.55))
        for t in range(T):
            ax[1, t].imshow(x[t, 0], cmap="gray", vmin=-25, vmax=0)
            ax[0, t].set_title(f"{rd[b, t]:+.0f} d" + (" (labelled)" if t == post[b] else ""), fontsize=7.5,
                               color="#c0392b" if t == post[b] else "k")
            if t == 0:
                continue
            lab = y[b]
            is_lab = t == post[b]
            if is_lab:
                ax[0, t].imshow(lab + 1, cmap=LAB, vmin=0, vmax=2, interpolation="nearest")
            else:
                for sp in ax[0, t].spines.values():
                    sp.set_visible(False)
            for r, k in enumerate(rows):
                p, inf = res[k]
                a = ax[2 + r, t]
                a.imshow(p[b, t - 1], cmap=PRED, vmin=0, vmax=1, interpolation="nearest")
                if is_lab:
                    a.set_title(f"mIoU {miou(p[b, t - 1], lab):.2f}", fontsize=6.5, pad=1.5)
                if inf is not None:
                    sel = (inf["sel_b"] == b) & (inf["sel_t"] == t)
                    ys, xs = inf["win_y"], inf["win_x"]
                    for yy, xx in zip(ys[sel], xs[sel]):
                        a.add_patch(Rectangle((xx - .5, yy - .5), CP, CP, fill=False, ec="#1baf7a", lw=0.6))
        for a in ax.flat:
            a.set_xticks([]), a.set_yticks([])
        ax[1, 0].set_ylabel("S1 VV (dB)", fontsize=7)
        ax[0, 0].axis("off")
        ax[0, 0].text(0.95, 0.5, "GEOID-Flood label", ha="right", va="center", fontsize=7.5,
                      transform=ax[0, 0].transAxes)
        for r, lab in enumerate(rows):
            ax[2 + r, 0].axis("off")
            ax[2 + r, 0].text(0.95, 0.5, lab, ha="right", va="center", fontsize=7.5, transform=ax[2 + r, 0].transAxes)
        fig.suptitle(f"{ds.recs[i]['key']} q{ds.recs[i]['quad']} | blue = flood (label: grey = unlabelled) | "
                     f"mIoU vs the GEOID-Flood label on its date | green = 32 px crops "
                     f"({q:.1%} of all sequence slots) | {ck}",
                     fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        path = f"figures/geoidchange/tiletrack_pred{kw.get('tag', '')}_{b}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(path, ds.recs[i]["key"])


if __name__ == "__main__":
    main(sys.argv[1:])
