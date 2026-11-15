"""Why does no selector beat random on GEOID's pair? Per window of the 8 x 8 crop grid (8 px):
the coarse pass's errors, what a crop there actually fixes (every window cropped), and each
selector's score; plus final IoU for every (trained-with, evaluated-with) selector pair.

    python -m exp.geoidchange.inspect_selectors entropy=<ckpt> random=<ckpt> oracle=<ckpt>
"""
import json
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from exp.geoidchange.harness import DB_FLOOR, NODATA, Chips, IoU, eval_ids, to_sample  # noqa: E402
from exp.geoidchange.mixbi import MixBi  # noqa: E402

logging.disable(logging.INFO)
SELS = ("random", "entropy", "wunc", "var", "dbdrop", "featdiff", "oracle")
CP, Q = 8, 0.25
OUT = "results/geoidchange"


def batches(c, ids, bs=128):
    for k in range(0, len(ids), bs):
        b = ids[k:k + bs]
        g = np.stack([np.asarray(c.G[i], np.float32) for i in b])
        g = np.where(g != NODATA, g / 100, DB_FLOOR)
        days = np.array([[c.recs[i]["pre"], c.recs[i]["post"]] for i in b])
        y = np.stack([c.label(i) for i in b])
        yield b, g, to_sample(g, days, np.ones(days.shape, bool)), torch.from_numpy(y)


def win(m):
    """(B, 64, 64) -> (B, 64) window means / sums ordered row-major."""
    return F.avg_pool2d(m[:, None].float(), CP)[:, 0].flatten(1)


@torch.no_grad()
def analyse(net, c, ids, tag):
    net.eval()
    k = round(Q * 64)
    rows = {s: [] for s in SELS + ("gain",)}
    stats = {s: {"err_recall": [], "gain_capt": []} for s in SELS}
    ious = {s: IoU() for s in SELS + ("gain", "none", "fix_band", "fix_region")}
    band_err = tot_err = 0
    fixed = {s_: 0.0 for s_ in SELS + ("gain", "all")}
    nchips = 0
    keep = []
    for b, g, smp, y in batches(c, ids):
        s, lr, enc, f, m0, wm = net.coarse(smp)
        yc = y.cuda()
        ok = (yc >= 0)
        p0 = m0.argmax(1)
        err0 = ((p0 != yc) & ok).float()                                  # (B, 64, 64)
        W = 8
        all_idx = torch.arange(64, device=yc.device)[None].expand(len(b), 64)
        out_all, _, _ = net.crops(s, lr, enc, m0, wm, all_idx, W)
        err1 = ((out_all.argmax(1) != yc) & ok).float()
        gain = (win(err0) - win(err1)) * CP * CP                          # pixels fixed per window
        e0 = win(err0) * CP * CP
        sc = {sel: win(net.scores(sel, s, m0, wm, f, yc)) for sel in SELS}
        sc["gain"] = gain + torch.rand_like(gain) * 1e-3                  # the best possible picks
        top_err = e0.topk(k, 1).indices
        best_gain = gain.topk(k, 1).values.clamp(min=0).sum(1)
        fixed["all"] += float(gain.sum())
        nchips += len(b)
        for sel in SELS + ("gain",):
            idx = sc[sel].topk(k, 1).indices
            fixed[sel] += float(gain.gather(1, idx).sum())
            if sel in stats:
                hit = (idx[:, :, None] == top_err[:, None, :]).any(2).float().mean(1)
                capt = gain.gather(1, idx).sum(1) / best_gain.clamp(min=1)
                m = e0.sum(1) > 0
                stats[sel]["err_recall"] += hit[m].tolist()
                stats[sel]["gain_capt"] += capt[best_gain > 0].tolist()
            out, _, _ = net.crops(s, lr, enc, m0, wm, idx, W)
            ious[sel].add(out.argmax(1).cpu().numpy(), y.numpy())
        ious["none"].add(p0.cpu().numpy(), y.numpy())
        # errors within 4 px of a label boundary (what finer resolution could fix) vs the rest
        fl = (yc == 1).float()[:, None]
        edge = (F.max_pool2d(fl, 3, 1, 1) != -F.max_pool2d(-fl, 3, 1, 1)).float()
        band = F.max_pool2d(edge, 9, 1, 4)[:, 0] > 0
        band_err += float((err0.bool() & band).sum()); tot_err += float(err0.sum())
        fix_b = torch.where(band, yc.clamp(min=0), p0)
        fix_r = torch.where(~band, yc.clamp(min=0), p0)
        ious["fix_band"].add(fix_b.cpu().numpy(), y.numpy())
        ious["fix_region"].add(fix_r.cpu().numpy(), y.numpy())
        if len(keep) < 1:
            keep.append(dict(b=b, g=g, y=y.numpy(), p0=m0.softmax(1)[:, 1].cpu().numpy(),
                             err0=err0.cpu().numpy(), gain=gain.cpu().numpy(),
                             sc={k_: v.cpu().numpy() for k_, v in sc.items()},
                             y3=np.stack([np.asarray(c.Y[i]) for i in b])))
    res = {"model": tag, "iou": {k_: round(v.get(), 4) for k_, v in ious.items()},
           "err_recall": {k_: round(float(np.mean(v["err_recall"])), 3) for k_, v in stats.items()},
           "px_fixed_per_chip": {k_: round(v / nchips, 2) for k_, v in fixed.items()},
           "err_in_boundary_band": round(band_err / max(tot_err, 1), 3)}
    return res, keep[0]


def figure(K, tag, n=6):
    """n chips with flood: inputs, label, coarse map, its errors, crop gain, selector maps."""
    yv = K["y"]
    flood = (yv == 1).mean((1, 2))
    pick = [i for i in np.argsort(-np.abs(flood - 0.3)) if 0.05 < flood[i] < 0.8][-n:]
    cols = ["pre VV", "post VV", "label", "coarse P(flood)", "coarse errors", "crop gain"] + \
        [s for s in SELS if s != "featdiff"]
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(1.9 * len(cols), 2.0 * len(pick)))
    for r, i in enumerate(pick):
        imgs = [K["g"][i, 0, 0], K["g"][i, 1, 0], K["y3"][i], K["p0"][i], K["err0"][i],
                K["gain"][i].reshape(8, 8)] + [K["sc"][s][i].reshape(8, 8) for s in cols[6:]]
        for cc, (name, im) in enumerate(zip(cols, imgs)):
            a = ax[r, cc]
            kw = dict(cmap="gray", vmin=-25, vmax=0) if "VV" in name else \
                dict(cmap="tab10", vmin=0, vmax=9) if name == "label" else \
                dict(cmap="RdBu", vmin=-20, vmax=20) if name == "crop gain" else dict(cmap="magma")
            if name == "label":
                im = np.where(im == 255, 7, im).astype(float)
            a.imshow(im, interpolation="nearest", **kw)
            if cc >= 5:                     # windows: outline the top 25% (16 of 64)
                v = K["gain"][i] if name == "crop gain" else K["sc"][name][i]
                for j in np.argsort(-v)[:16]:
                    a.add_patch(Rectangle((j % 8 - .5, j // 8 - .5), 1, 1, fill=False,
                                          ec="lime", lw=1.2))
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(name, fontsize=9)
    fig.suptitle(f"GEOID pair, model trained with '{tag}' crops: green = the 16 windows picked "
                 f"(crop gain: the 16 best)", fontsize=10)
    fig.tight_layout()
    p = f"figures/geoidchange/selectors_{tag}.png"
    fig.savefig(p, dpi=110)
    return p


def main(argv):
    ck = dict(a.split("=", 1) for a in argv)
    c = Chips("val")
    ids = eval_ids(c, 2000)
    for tag, path in ck.items():
        net = MixBi(16, CP, "water").cuda()
        net.load_state_dict(torch.load(path, map_location="cuda"))
        res, K = analyse(net, c, ids, tag)
        print(json.dumps(res), flush=True)
        open(f"{OUT}/inspect_selectors.jsonl", "a").write(json.dumps(res) + "\n")
        print(figure(K, tag), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
