"""Training dynamics (2026-11-16): val metric + train loss per epoch, round 1 (seed 0), each MiSTR
pair (q.25) against its two fixed end points (S{c}Tsea, S{f}Tmon), + the warm-up pilots (5+15 on
BioMassters, one-way warm-up). MiSTR's warm-up epochs pick crops with the label oracle (val too),
so they are drawn faded. Parsed from logs/<run>_<link>_<job>.out.
Understanding figure -> figures/val_dynamics_<task>.png

    python -m exp.viz.val_dynamics --task biomassters|pastis
"""
import argparse
import glob
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

M = "mistr_{t}_{p}_q25_{w}_seed0_{h}"
RUNS = {
    "biomassters": {
        "epochs": 20, "metric": "val RMSE (lower is better)", "loss": "train loss (standardized MSE)",
        "pairs": {
            "S16+S8": {"fixed S16Tsea": "fixed_biomassters_S16Tsea_ep20_seed0_6c573848",
                       "fixed S8Tmon": "fixed_biomassters_S8Tmon_ep20_seed0_5ba1844e",
                       "MiSTR round 1": ("mistr_biomassters_S16Tsea+S8Tmon_q25_woracle10_ep20_seed0_07c42c15", 10),
                       "MiSTR 5+15": ("mistr_biomassters_S16Tsea+S8Tmon_q25_woracle5_ep20_seed0_c0baa989", 5),
                       "MiSTR one-way warm-up": ("mistr_biomassters_S16Tsea+S8Tmon_q25_woracle10-ow_ep20_seed0_042e9c79", 10)},
            "S12+S6": {"fixed S12Tsea": "fixed_biomassters_S12Tsea_ep20_seed0_1ec4c40f",
                       "fixed S6Tmon": "fixed_biomassters_S6Tmon_ep20_seed0_f90a970b",
                       "MiSTR round 1": ("mistr_biomassters_S12Tsea+S6Tmon-w12_q25_woracle10_ep20_seed0_084cebcb", 10),
                       "MiSTR 5+15": ("mistr_biomassters_S12Tsea+S6Tmon-w12_q25_woracle5_ep20_seed0_9c02249b", 5),
                       "MiSTR one-way warm-up": ("mistr_biomassters_S12Tsea+S6Tmon-w12_q25_woracle10-ow_ep20_seed0_02cb90fa", 10)}}},
    "pastis": {
        "epochs": 100, "metric": "val mIoU (higher is better)", "loss": "train loss (cross-entropy)",
        "pairs": {
            "S16+S8": {"fixed S16Tsea": "fixed_pastis_S16Tsea_ep100_seed0_1c2a9a55",
                       "fixed S8Tmon": "fixed_pastis_S8Tmon_ep100_seed0_df8d0c18",
                       "MiSTR round 1": ("mistr_pastis_S16Tsea+S8Tmon_q25_woracle50_ep100_seed0_1f0b9cc6", 50),
                       "MiSTR one-way warm-up": ("mistr_pastis_S16Tsea+S8Tmon_q25_woracle50-ow_ep100_seed0_4e23c92c", 50)},
            "S12+S6": {"fixed S12Tsea": "fixed_pastis_S12Tsea_ep100_seed0_859d6087",
                       "fixed S6Tmon": "fixed_pastis_S6Tmon_ep100_seed0_13489da0",
                       "MiSTR round 1": ("mistr_pastis_S12Tsea+S6Tmon-w12_q25_woracle50_ep100_seed0_ca93d19a", 50),
                       "MiSTR one-way warm-up": ("mistr_pastis_S12Tsea+S6Tmon-w12_q25_woracle50-ow_ep100_seed0_d2545592", 50)}}},
}
COLOR = {"coarse": ("#8a8f98", "-"), "fine": ("#3d4148", "-"), "MiSTR round 1": ("#2a6fdb", "-"),
         "MiSTR 5+15": ("#e07b28", "-"), "MiSTR one-way warm-up": ("#2a9d6f", "--")}


def style(lab):
    if lab.startswith("fixed"):
        return COLOR["fine" if lab.endswith("Tmon") else "coarse"]
    return COLOR[lab]


def curves(stem):
    """-> (train losses, val primaries) per epoch, over the run's chain links in order."""
    files = sorted(glob.glob(f"logs/{stem}_[0-9]*_*.out"),
                   key=lambda f: int(re.search(rf"{re.escape(stem)}_(\d+)_", f).group(1)))
    ep = {}
    for f in files:     # (a resumed link may repeat no epoch: keyed by epoch number)
        for e, t, v in re.findall(r"^epoch (\d+)/\d+ .*?\n\s+train_loss ([0-9.]+).*?\| val primary "
                                  r"([0-9.]+)", open(f).read(), flags=re.M):
            ep[int(e)] = (float(t), float(v))
    ks = sorted(ep)
    return [ep[k][0] for k in ks], [ep[k][1] for k in ks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="biomassters", choices=sorted(RUNS))
    a = ap.parse_args()
    R = RUNS[a.task]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150, sharex=True)
    for j, (pair, runs) in enumerate(R["pairs"].items()):
        for lab, r in runs.items():
            stem, s1 = r if isinstance(r, tuple) else (r, 0)
            tr, va = curves(stem)
            if not va:
                print("no log:", stem)
                continue
            c, ls = style(lab)
            ep = list(range(1, len(va) + 1))
            mk = dict(marker="o", ms=3) if R["epochs"] <= 20 else {}
            for i, y in enumerate((va, tr)):
                ax = axes[i, j]
                if s1:      # warm-up: label-oracle crops, faded
                    ax.plot(ep[:s1], y[:s1], ls, color=c, lw=1.2, alpha=.35)
                    ax.plot(ep[s1 - 1:], y[s1 - 1:], ls, color=c, lw=2, **mk,
                            label=lab if i == 0 else None)
                    ax.axvline(s1 + .5, color=c, lw=.6, ls=":", alpha=.6)
                else:
                    ax.plot(ep, y, ls, color=c, lw=2, **mk, label=lab if i == 0 else None)
        axes[0, j].set_title(f"{a.task} {pair} (q.25), round 1, seed 0", fontsize=10)
        axes[1, j].set_xlabel("epoch")
        tail = [l.get_ydata()[-1] for l in axes[0, j].get_lines() if len(l.get_ydata()) > 2]  # (not axvline)
        if a.task == "biomassters":
            axes[0, j].set_ylim(31.5, 39.5)
            axes[1, j].set_ylim(0.17, 0.45)
        else:
            axes[0, j].set_ylim(min(tail) - .1, max(tail) + .04)   # (clips the frozen-encoder epochs)
    axes[0, 0].set_ylabel(R["metric"])
    axes[1, 0].set_ylabel(R["loss"])
    for ax in axes.flat:
        ax.grid(alpha=.25, lw=.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for j in range(2):
        axes[0, j].legend(fontsize=7.5, frameon=False,
                          loc="upper right" if a.task == "biomassters" else "lower right")
    fz = R["epochs"] // 5
    fig.text(0.5, 0.005, "Faded: MiSTR warm-up epochs (label-oracle crops, val included); dotted "
             "line: switch to the selector (fresh optimizer, lr 1e-4). Fixed: encoder frozen "
             f"epochs 1-{fz}, lr 1e-4 after.", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, .02, 1, 1))
    out = f"figures/val_dynamics_{a.task}.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
