"""Show fetched GRD series (data/GEOID-Flood-series-grd/cache): per chip, every date (VV dB),
the label and GEOID's own post; the post date in red, the CEMS event date marked.

    python -m exp.geoidchange.show_grd_series [--split val --n 6]
"""
import argparse
import datetime as dt
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = "data/GEOID-Flood-series-grd/cache"


def main(split, n, seed):
    recs = json.load(open(f"{ROOT}/{split}.json"))
    X = np.memmap(f"{ROOT}/{split}.x", dtype=np.int16, mode="r").reshape(-1, 2, 64, 64)
    Y = np.load(f"{ROOT}/{split}.y.npy", mmap_mode="r")
    G = np.load(f"{ROOT}/{split}.geoid.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    flood = np.array([(np.asarray(Y[i]) == 2).mean() for i in range(len(recs))])
    events = {}
    for i in rng.permutation(len(recs)):           # one chip per event, with flood, full series
        e = recs[i]["chip"].split("-")[0]
        if e not in events and 0.15 < flood[i] < 0.7 and recs[i]["A"] >= 12:
            events[e] = int(i)
        if len(events) == n:
            break
    pick = list(events.values())
    T = max(recs[i]["A"] for i in pick)
    fig, ax = plt.subplots(len(pick), T + 2, figsize=(1.25 * (T + 2), 1.45 * len(pick)))
    for r, i in enumerate(pick):
        rec = recs[i]
        a = np.asarray(X[rec["off"]:rec["off"] + rec["A"], 0]).astype(np.float32)
        a = np.where(a == -32768, np.nan, a / 100)
        ax[r, 0].imshow(np.where(np.asarray(Y[i]) == 255, 3, np.asarray(Y[i])), cmap="tab10",
                        vmin=0, vmax=9, interpolation="nearest")
        ax[r, 0].set_ylabel(rec["chip"].split("@")[0], fontsize=7)
        g = np.asarray(G[i, 1, 0]).astype(np.float32)
        ax[r, 1].imshow(np.where(g == -32768, np.nan, g / 100), cmap="gray", vmin=-25, vmax=0)
        for t in range(T):
            x = ax[r, t + 2]
            x.set_xticks([]); x.set_yticks([])
            if t >= rec["A"]:
                x.axis("off")
                continue
            d = rec["day"][t]
            x.imshow(a[t], cmap="gray", vmin=-25, vmax=0, interpolation="nearest")
            day = dt.date(1970, 1, 1) + dt.timedelta(d)
            is_post = d == rec["post"]
            before = d < rec["event"]
            x.set_title(day.strftime("%y-%m-%d") + (" POST" if is_post else ""),
                        fontsize=6.5, color="red" if is_post else ("black" if before else "gray"))
            if is_post:
                for s in x.spines.values():
                    s.set_edgecolor("red"); s.set_linewidth(2)
        for c in (0, 1):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0:
            ax[r, 0].set_title("label", fontsize=7)
            ax[r, 1].set_title("GEOID post", fontsize=7)
    fig.suptitle(f"GRD series fetched from CDSE ({split}), VV dB -25..0. Black titles: before the "
                 "CEMS event, gray: after, red: GEOID's post date. Label: blue bg, orange "
                 "permanent water, green flood, red unlabelled", fontsize=8)
    fig.tight_layout()
    out = f"figures/geoidchange/grd_series_{split}.png"
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.split, a.n, a.seed)
