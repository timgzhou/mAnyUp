"""Do the models track the flood over time? Over the LongTrack test series (optionally with the event placed at
several positions, ks=), per pass offset o from the labelled date, mean over series:
  (a) the share of the quadrant each model predicts as FLOOD -- should peak at o = 0 and stay higher next to the
      event than far from it;
  (b) on the label's flood pixels, the share predicted flood (labelled-date recall at o = 0; persistence nearby);
  (c) on the label's permanent-water pixels, the share predicted permanent water (should stay flat).
Models: fixed S_L, MiSTR S_L & S_C, fixed S_C (combo LcC) -- does MiSTR's small extra compute move fixed S_L
towards fixed S_C? Legend: mean tokens per series. No S1-intensity proxy: only model outputs and the label.

    python -m exp.viz.geoid_tracklong_offsets [T=32 ref_n=0 seed=0 q=0.25 combo=64c32 ks=8,12,16,20,24
                                               budget=sample|batch prefix=... long_root=... tag=... n=0 out=NAME]
      -> figures/geoidchange/tracklong_offsets_{tag}_{combo}_s{seed}.pdf (+ .json)
      out=NAME -> figures/geoidchange/NAME.pdf + figures/geoidchange/data/NAME.json
"""
import json
import sys

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exp.geoidchange.tiletrack import EventTrack, LongTrack, collate  # noqa: E402
from exp.viz.geoid_tilepair_tradeoff import INK, MUTED  # noqa: E402
from exp.viz.geoid_tracklong_example import CK, MODEL_COL, models  # noqa: E402

MODEL_COL = {**MODEL_COL, "fix128": "#c8c7c2"}

plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8})


@torch.no_grad()
def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    T, R, seed, q = int(kw.get("T", 32)), int(kw.get("ref_n", 0)), int(kw.get("seed", 0)), float(kw.get("q", 0.25))
    combo = kw.get("combo", "64c32")
    if kw.get("long_root"):
        LongTrack.root = kw["long_root"]
    ks = [int(x) for x in kw["ks"].split(",")] if kw.get("ks") else None
    ds = LongTrack("test", T, n=int(kw.get("n", 0)), ks=ks)
    ms = models(T, R, seed, q, combo, kw.get("prefix"))
    if kw.get("with128") == "1":                     # also fixed S128 (light grey)
        b = kw.get("prefix") or f"trkL_T{T}_r{R}_"
        ms.insert(0, ("fix128", "fixed $S_{128}$", f"{b}fix128_s{seed}", 128, 32, 0.0))
    import os
    miss = [m[2] for m in ms if not os.path.exists(f"{CK}/{m[2]}.pt")]
    if miss:
        print("not trained yet, skipped:", miss)
    ms = [m for m in ms if m[2] not in miss]
    nets = {}
    for key, lab, ck, lr, cp, qq in ms:
        net = EventTrack(lr, cp, "self" if R == 0 else "cat", 3).cuda().eval()
        net.load_state_dict(torch.load(f"{CK}/{ck}.pt", map_location="cuda"))
        net.q_unit, net.ref_n = "abs", R
        net.budget_scope = kw.get("budget", "sample") if qq > 0 else "sample"
        nets[key] = (net, qq)
    OFF = range(-(T - 1), T)
    # per offset: [n series, sum flood share, label-flood px, pred flood on them, label-perm px, pred perm on them]
    cnt = {key: {o: np.zeros(6) for o in OFF} for key in nets}
    toks = {key: 0.0 for key in nets}
    n = 0
    for s, d, v, post, y, _, _, _ in DataLoader(ds, batch_size=8, num_workers=7, collate_fn=collate,
                                                pin_memory=True, prefetch_factor=4, shuffle=True,
                                                generator=torch.Generator().manual_seed(0)):
        yy = y.cuda()
        fl, pm = yy == 2, yy == 1
        vb = v.cuda()
        B = len(post)
        n += B
        for key, (net, qq) in nets.items():
            out, _, info = net(s, d, v, post, "joint", qq)
            toks[key] += info["lr_tokens"] + info["crops"]
            p = out.argmax(2)                                                # (B, T-1, S, S): pass t -> t-1
            share = (p == 2).float().mean((2, 3))                            # (B, T-1)
            pf = ((p == 2) & fl[:, None]).sum((2, 3))
            pp = ((p == 1) & pm[:, None]).sum((2, 3))
            nf, npm = fl.sum((1, 2)), pm.sum((1, 2))
            for b in range(B):
                k = int(post[b])
                for t in range(1, T):
                    if not vb[b, t]:
                        continue
                    c = cnt[key][t - k]
                    c += [1, float(share[b, t - 1]), int(nf[b]), int(pf[b, t - 1]), int(npm[b]), int(pp[b, t - 1])]
    lo, hi = int(kw.get("lo", -12)), int(kw.get("hi", 12))
    o = [x for x in OFF if lo <= x <= hi and cnt[ms[0][0]][x][0] >= 20]
    res = {key: {x: dict(flood_share=c[x][1] / c[x][0], recall=c[x][3] / max(c[x][2], 1),
                         perm_kept=c[x][5] / max(c[x][4], 1), n=int(c[x][0])) for x in o} for key, c in cnt.items()}
    tag = kw.get("tag", f"T{T}_r{R}")
    stem = f"figures/geoidchange/tracklong_offsets_{tag}_{combo}_s{seed}"
    js = stem + ".json"
    if kw.get("out"):                                # figure name in figures/geoidchange, its numbers in data/
        stem, js = f"figures/geoidchange/{kw['out']}", f"figures/geoidchange/data/{kw['out']}.json"
    json.dump({"tokens": {k: v / n for k, v in toks.items()}, "res": res}, open(js, "w"), indent=1)
    fig, ax = plt.subplots(1, 3, figsize=(6.875, 2.4))
    for key, lab, *_ in ms:
        kw_l = dict(color=MODEL_COL[key], lw=1.4 if key == "mix" else 1.0, marker="o", ms=2.2,
                    label=f"{lab}, {toks[key] / n:.0f} tok")
        ax[0].plot(o, [res[key][x]["flood_share"] for x in o], **kw_l)
        ax[1].plot(o, [res[key][x]["recall"] for x in o], **kw_l)
        ax[2].plot(o, [res[key][x]["perm_kept"] for x in o], **kw_l)
    titles = ["(a) predicted flood, share of quadrant", "(b) label-flood px predicted flood",
              "(c) label-permanent px predicted permanent"]
    for a, tt in zip(ax, titles):
        a.set_title(tt, fontsize=7.5, loc="left")
        a.axvline(0, color="#c0392b", lw=0.6, ls=":")
        a.set_xlabel("passes from the labelled date", fontsize=7)
        a.grid(True, color="#e6e5e1", lw=0.5)
        a.tick_params(labelsize=6.5, colors=MUTED)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[1].set_ylim(0, 1)
    ax[2].set_ylim(0, 1)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.1))
    pos = f", event at passes {ks}" if ks else ""
    fig.suptitle(f"Flood over time, test (T = {T}, {'no reference' if R == 0 else 'reference = pass 0'}, seed {seed}, "
                 f"{len(ds)} series{pos}, {kw.get('budget', 'sample')} budget)", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    print(stem + ".pdf", {k: round(v / n) for k, v in toks.items()})
    for x in (-4, -2, -1, 0, 1, 2, 4):
        if x in o:
            print(x, {k: (round(res[k][x]["flood_share"], 3), round(res[k][x]["recall"], 3)) for k in nets})


if __name__ == "__main__":
    main(sys.argv[1:])
