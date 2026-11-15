"""Temporal MiSTR on GEOID 512 px same-orbit series: where entropy zooms in, and the per-pass flood timeline.

Model: EventSeq 64c32 entropy q .25 (early reference, no target at post +-1), tscore max. Each test crop gets
a T=8 window with the CEMS post scene at position 4 when the series allows it (4 pre passes, 3 after). The
coarse map m_t = head(f_t - mean f_{0..2}) exists for every pass t >= 1; the crops are FORCED at each pass in
turn (tsel oracle with post := t), so every pass gets its own entropy windows and zoomed prediction, not only
the picked one. The CEMS label exists only for the post scene; its outline is drawn on every pass.

    python -m exp.viz.geoid_tileseq_viz [ckpt=...] [n_show=8]
      -> figures/geoidchange/tileseq_samples_{i}.png, tileseq_timeline.{png,pdf},
         results/geoidchange/tileseq_timeline.npz
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402

from exp.geoidchange.tileseq import EventSeq, Series, collate  # noqa: E402

OUT = Path("figures/geoidchange")
CK = "checkpoints/geoidchange/ts2en_64c32_entropy_q0.25_tnear_rise_s0.pt"
K_POST, T, Q, CP, LR = 4, 8, 0.25, 32, 64
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})


def outline(y):
    f = y == 1
    return f & ~binary_erosion(f, iterations=2)


@torch.no_grad()
def run(net, ds, idxs):
    """For crops idxs: per-pass coarse prob, entropy windows, forced zoomed map, picked pass."""
    items = [ds[i] for i in idxs]
    s, d, v, post, y, vv, rd = collate(items)
    B = len(idxs)
    out = dict(x=np.stack([it[0] for it in items]), y=y.numpy(), post=post.numpy(), rday=rd.numpy(),
               valid=v.numpy())
    o, m0, m, ts, _, _ = net(s, d, v, post, "score", Q, "entropy")
    out["pick"] = ts.cpu().numpy()
    out["iou_pick_full"] = o.argmax(1).cpu().numpy()
    pc = m.float().softmax(2)[:, :, 1]                                          # (B, T-1, H, W)
    out["coarse"] = pc.cpu().numpy().astype(np.float16)
    out["score"] = pc.mean((2, 3)).cpu().numpy()
    mix, wins = [], []
    for t in range(1, T):
        tt = torch.full((B,), t, dtype=torch.long)
        o, m0, *_ = net(s, d, v, tt, "oracle", Q, "entropy")
        mix.append(o.float().softmax(1)[:, 1].cpu().numpy().astype(np.float16))
        lp = m0.float().log_softmax(1)
        u = -(lp.exp() * lp).sum(1)
        win = F.avg_pool2d(u[:, None], CP)[:, 0]
        W = win.shape[-1]
        k = max(1, round(Q * W * W))
        ix = win.flatten(1).topk(k, 1).indices.cpu().numpy()
        wins.append(np.stack([(ix // W) * CP, (ix % W) * CP], -1))            # (B, k, 2) y, x
        if t == 1:
            out["entropy"] = [None] * (T - 1)
        out["entropy"][t - 1] = u.cpu().numpy().astype(np.float16)
    out["mix"] = np.stack(mix, 1)                                              # (B, T-1, H, W)
    out["wins"] = np.stack(wins, 1)                                            # (B, T-1, k, 2)
    out["entropy"] = np.stack(out["entropy"], 1)
    return out


def sample_fig(o, b, rec, path):
    x, y, k, rd, pick = o["x"][b], o["y"][b], o["post"][b], o["rday"][b], o["pick"][b]
    ol = outline(y)
    fig, ax = plt.subplots(5, T, figsize=(T * 1.55, 5 * 1.62))
    ref = x[:3, 0].mean(0)
    for t in range(T):
        vvdb = x[t, 0]
        ax[0, t].imshow(vvdb, cmap="gray", vmin=-25, vmax=0)
        ax[4, t].imshow(vvdb - ref, cmap="RdBu", vmin=-8, vmax=8)
        tag = " CEMS" if t == k else ""
        tag += " *pick" if t == pick else ""
        ax[0, t].set_title(f"{rd[t]:+.0f} d{tag}", fontsize=7.5,
                           color="#c0392b" if t == k else ("#2a78d6" if t == pick else "k"))
        if t == 0:
            for r in range(1, 4):  # noqa: B007
                ax[r, 0].text(0.5, 0.5, ["reference\npass", "", ""][r - 1] if r == 1 else "",
                              ha="center", va="center", transform=ax[r, 0].transAxes, fontsize=7)
            continue
        pc = o["coarse"][b, t - 1].astype(np.float32)
        ax[1, t].imshow(pc, cmap="Blues", vmin=0, vmax=1)
        ax[1, t].set_title(f"mean p {o['score'][b, t - 1]:.3f}", fontsize=7)
        u = o["entropy"][b, t - 1].astype(np.float32)
        ax[2, t].imshow(u, cmap="magma", vmin=0, vmax=0.7)
        for wy, wx in o["wins"][b, t - 1]:
            hot = u[wy:wy + CP, wx:wx + CP].mean() > 0.05                     # else an arbitrary tie
            ax[2, t].add_patch(Rectangle((wx - .5, wy - .5), CP, CP, fill=False, ec="#1baf7a",
                                         lw=0.5 if hot else 0.3, alpha=1 if hot else 0.25))
        pm = o["mix"][b, t - 1].astype(np.float32)
        ax[3, t].imshow(pm > 0.5, cmap="Blues", vmin=0, vmax=1.4)
        for r in (1, 3, 4):
            yy, xx = np.nonzero(ol)
            ax[r, t].scatter(xx, yy, s=0.02, c="#c0392b", lw=0, alpha=0.6)
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
    for r, lab in enumerate(["S1 VV (dB)", "coarse ps64\nflood prob", "entropy +\nzoom windows",
                             "MiSTR map\n(zoom at this pass)", "VV change vs\npasses 0-2 (dB)"]):
        ax[r, 0].set_ylabel(lab, fontsize=7.5)
    fig.suptitle(f"{rec['key']} q{rec['quad']} | red = CEMS flood outline (post scene only), "
                 f"green = {CP} px windows (q {Q}; faint = entropy ~0, arbitrary) | days = real days from the CEMS scene", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def timeline(net, ds, bs=8):
    """Over all test crops: per pass offset from post, predicted flood area, IoU with the post label and
    VV change in labelled flood px (vs the 3 early passes). Rows keyed by offset in passes and real days."""
    rows = []
    for i0 in range(0, len(ds), bs):
        idx = list(range(i0, min(i0 + bs, len(ds))))
        o = run(net, ds, idx)
        for b in range(len(idx)):
            y, k = o["y"][b], o["post"][b]
            lab = y == 1
            ok = y >= 0
            nl = lab.sum()
            ref = o["x"][b, :3, 0].mean(0)
            for t in range(1, T):
                p = o["mix"][b, t - 1].astype(np.float32) > 0.5
                pc = o["coarse"][b, t - 1].astype(np.float32) > 0.5
                inter, uni = (p & lab & ok).sum(), ((p | lab) & ok).sum()
                rows.append((i0 + b, t - k, o["rday"][b, t], nl, (p & ok).sum(), (pc & ok).sum(), inter, uni,
                             ok.sum(), float((o["x"][b, t, 0] - ref)[lab].mean()) if nl else np.nan,
                             int(o["pick"][b] == t), o["valid"][b, t], k))
        if i0 % 400 == 0:
            print(i0, len(ds), flush=True)
    return np.array(rows, dtype=np.float64)


COLS = ["crop", "off", "rday", "nlab", "npred", "npred_coarse", "inter", "union", "nok", "dvv", "picked",
        "valid", "k"]


def timeline_fig(R, path):
    c = {n: i for i, n in enumerate(COLS)}
    fl = R[:, c["nlab"]] > 0.01 * R[:, c["nok"]]                                # flooded crops (> 1 %)
    full = np.zeros(len(R), bool)
    for crop in np.unique(R[:, 0]):                                            # crops with post at K_POST
        sel = R[:, 0] == crop
        full[sel] = R[sel, c["k"]][0] == K_POST
    offs = np.arange(-3, 4)
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8))
    for grp, col, lab in ((fl & full, "#2a78d6", "flooded crops (CEMS > 1 %)"),
                          (~fl & full, "#888888", "non-flooded crops")):
        a, cs, io, dv, pk = [], [], [], [], []
        for d in offs:
            m = grp & (R[:, c["off"]] == d)
            ratio = R[m, c["npred"]] / np.maximum(R[m, c["nlab"]], 1) if col != "#888888" else \
                R[m, c["npred"]] / R[m, c["nok"]] * 100
            a.append(np.median(ratio))
            cs.append(np.median(R[m, c["npred_coarse"]] / np.maximum(R[m, c["nlab"]], 1)))
            io.append(R[m, c["inter"]].sum() / max(R[m, c["union"]].sum(), 1))
            dv.append(np.nanmedian(R[m, c["dvv"]]))
            pk.append(R[m, c["picked"]].mean())
        if col != "#888888":
            ax[0].plot(offs, a, "-o", color=col, ms=3.5, label="MiSTR (zoom at that pass)")
            ax[0].plot(offs, cs, "--o", color=col, ms=3, mfc="white", alpha=.7, label="coarse ps64 only")
            ax[1].plot(offs, io, "-o", color=col, ms=3.5)
            ax[2].plot(offs, dv, "-o", color=col, ms=3.5, label="CEMS flood px")
        ax[3].plot(offs, pk, "-o", color=col, ms=3.5, label=lab)
    ax[0].set_title("predicted flood area / CEMS area\n(median, flooded crops)", fontsize=8)
    ax[0].axhline(1, color="#c0392b", lw=.6, ls=":")
    ax[0].legend(fontsize=6.5, frameon=False)
    ax[1].set_title("IoU of the pass's map with\nthe CEMS (post) label", fontsize=8)
    ax[2].set_title("VV change in CEMS flood px\nvs early passes (dB, data)", fontsize=8)
    ax[3].set_title("fraction of crops whose\npick (max score) is this pass", fontsize=8)
    ax[3].legend(fontsize=6.5, frameon=False)
    for a in ax:
        a.axvline(0, color="#c0392b", lw=.6)
        a.set_xticks(offs)
        a.set_xlabel("pass offset from the CEMS scene")
        a.grid(color="#e6e5e1", lw=.5)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    n = len(np.unique(R[fl & full, 0]))
    fig.suptitle(f"Per-pass timeline, test crops with the CEMS scene at window position {K_POST} "
                 f"({n} flooded); passes are 6 or 12 d apart", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    net = EventSeq(LR, CP, "diff").cuda().eval()
    net.load_state_dict(torch.load(kw.get("ckpt", CK), map_location="cuda"))
    net.ref_mode, net.ref_n, net.tscore = "early", 3, "max"
    ds = Series("test", T)
    ds.k_post = K_POST
    OUT.mkdir(parents=True, exist_ok=True)
    # sample choice: flooded crops (CEMS > 5 %) with the post at K_POST, spread over flood fraction
    frac = []
    for i, r in enumerate(ds.recs):
        yl = np.asarray(ds.Y[r["rec"]])[::4, ::4]
        if min(ds.positions(r, T), key=lambda p: abs(p - K_POST)) == K_POST:
            frac.append((float((yl == 2).mean()), i))
    best = {}                                                                  # one crop per activation
    for f, i in frac:
        a = ds.recs[i]["key"].split("-")[0]
        if f > 0.05 and (a not in best or abs(f - 0.2) < abs(best[a][0] - 0.2)):
            best[a] = (f, i)
    frac = sorted(best.values())
    n_show = int(kw.get("n_show", 8))
    pick = [frac[int(j)][1] for j in np.linspace(0, len(frac) - 1, n_show)]
    o = run(net, ds, pick)
    for j, i in enumerate(pick):
        sample_fig(o, j, ds.recs[i], OUT / f"tileseq_samples_{j}.png")
        print(OUT / f"tileseq_samples_{j}.png", ds.recs[i]["key"], "post", o["post"][j], "pick", o["pick"][j])
    if kw.get("timeline", "1") == "1":
        R = timeline(net, ds)
        np.savez("results/geoidchange/tileseq_timeline.npz", R=R, cols=COLS)
        timeline_fig(R, OUT / "tileseq_timeline")
        print(OUT / "tileseq_timeline.png")


if __name__ == "__main__":
    main(sys.argv[1:])
