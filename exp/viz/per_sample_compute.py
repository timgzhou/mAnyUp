"""Appendix figure: MiSTR spends its compute unevenly over samples.

    [density of high-resolution tokens per test sample] [4 test samples: S2 composite over label]

PASTIS, round-1 MiSTR S8Tsea+S4Tmon q 50 % (Fig 16's run), seed 0, threshold refit on val as at
test time. Counts: exp.bench.mistr_crop_spread (results/pastis/crop_spread/<run>.pt, the whole
test split); high-resolution tokens = crops x the fine tokens one crop adds (from the run's own
trace: (tokens_per_block - fixed S8Tsea's) / crops). The samples sit at the 5 / 35 / 65 / 95th
percentile of that count among test tiles >= 70 % labelled, ordered left to right by count; the
counts are not printed (the figure shows the content, the histogram the spread). Each picked
sample's count is recomputed here and must match the stored one within 5 % (bf16 differs across processes and batch sizes).
Composite = per-pixel median of the season mean composites the model sees (RGB, one stretch per
tile); label in Fig 16's palette (grey: void).

    python -m exp.viz.per_sample_compute  -> figures/paper/26_MiSTR-per-sample-compute.pdf
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import warnings  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from exp.viz import baselines_params as bp  # noqa: E402
from exp.viz import res_pairs_tradeoff as rp  # noqa: E402
from exp.viz import selector_samples as ss  # noqa: E402
from manyup.data.guidance import S2_RGB  # noqa: E402
from manyup.mistr.data_cpu import Collate, Paired  # noqa: E402

TASK, PAIR, Q = "pastis", "S8Tsea+S4Tmon", "50"
QUANTILES = (0.05, 0.35, 0.65, 0.95)
MIN_LABELLED = 0.7
OUT = pathlib.Path("figures/paper/26_MiSTR-per-sample-compute.pdf")
INFO = pathlib.Path("figures/per_sample_compute/info.json")    # the picked samples (not a figure)


def tokens_per_crop(run: str) -> float:
    d = pd.read_csv(f"results/{TASK}/mistr.csv", low_memory=False).drop_duplicates("run", keep="last")
    r = d[d.run == run].iloc[-1]
    f = d[d.run.str.match(rf"fixed_{TASK}_S{r['model.coarse_patch']:.0f}Tsea_ep100_seed0_[0-9a-f]+$")]
    return (r.tokens_per_block - f.tokens_per_block.iloc[-1]) / r.compute_crops_per_sample


def composite(task, seasons_s2):
    bands = list(ss.Paired_spec(task)["S2"].bands)
    x = seasons_s2.data.float().numpy()[:, [bands.index(b) for b in S2_RGB]]     # (NS, 3, H, W)
    x = np.where((x < -100) | (x == 0).all(1, keepdims=True), np.nan, x)
    x[~seasons_s2.frame_valid.numpy().astype(bool)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(x, 0).transpose(1, 2, 0)                                # (H, W, 3)
    lo, hi = np.nanpercentile(m, 1), np.nanpercentile(m, 99.5) * 1.15
    v = np.clip((m - lo) / (hi - lo + 1e-9), 0, 1) ** 0.9
    v[np.isnan(v).any(-1)] = ss.VOID
    return v


def label_rgb(target):
    tab = plt.get_cmap("tab20").colors
    pal = np.array([(0, 0, 0)] + [tab[i] for i in range(1, 19)] + [ss.VOID])
    t = np.asarray(target)
    return pal[np.where((t < 0) | (t > 18), 19, t)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--min_labelled", type=float, default=MIN_LABELLED)
    a = ap.parse_args()
    # round 1's run (ss.checkpoint also matches the stage-1-only warm-up checkpoints, _ep50)
    import glob
    c = [pathlib.Path(p).stem for p in glob.glob(f"checkpoints/mistr_{TASK}_{PAIR}_q{Q}_woracle50_ep100_seed0_*.pt")
         if not p.endswith("_state.pt")]
    if len(c) != 1:
        raise SystemExit(f"round-1 checkpoint: {c}")
    run = c[0]
    counts = torch.load(f"results/{TASK}/crop_spread/{run}.pt").numpy()
    k = tokens_per_crop(run)
    tok = counts * k
    task, cfg, model, sel = ss.build(run)
    ds = Paired(task, "test")
    ss._SPEC[task.name] = ds.spec
    if len(ds) != len(counts):
        raise SystemExit(f"test split {len(ds)} != stored counts {len(counts)}")
    col = Collate(task)
    void = ds.ds.SPEC.target.ignore_index if hasattr(ds.ds, "SPEC") else 19
    # labelled share per tile (target != void), from the items themselves
    labelled = []
    for i in range(len(ds)):
        y = col([ds[i]]).target[0].numpy()
        labelled.append(float(((y >= 0) & (y != void)).mean()))
    labelled = np.array(labelled)
    ok = np.where(labelled >= a.min_labelled)[0]
    picks = []
    for q in QUANTILES:
        target = np.quantile(tok[ok], q)
        cand = [i for i in ok[np.argsort(np.abs(tok[ok] - target))] if i not in picks]
        picks.append(int(cand[0]))
    picks.sort(key=lambda i: tok[i])
    info = []
    samples = []
    for i in picks:
        item = ds[i]
        r = ss.compute(task, model, sel, col([item]))
        # (bf16 at batch 1 vs the stored batch-32 pass: a few windows at the threshold may flip)
        # (and bf16 differs across processes: +-3 crops seen on the same sample between runs)
        if abs(r["crops"] - int(counts[i])) > max(5, 0.05 * counts[i]):
            raise SystemExit(f"sample {i}: recomputed {r['crops']} crops != stored {int(counts[i])}")
        if r["crops"] != int(counts[i]):
            print(f"note: sample {i} recomputed {r['crops']} vs stored {int(counts[i])} crops")
        samples.append((composite(task, item[1].modalities["S2"]), label_rgb(r["target"])))
        info.append({"index": i, "tile": ds.ds.sample_id(i), "crops": int(counts[i]),
                     "crops_recomputed": int(r["crops"]),
                     "hr_tokens": float(tok[i]), "labelled": round(float(labelled[i]), 3),
                     "quantile": round(float((tok[ok] < tok[i]).mean()), 3)})
        print(json.dumps(info[-1]), flush=True)

    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "font.family": ["Liberation Serif", "DejaVu Sans"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(6.875, 2.3), facecolor=rp.SURFACE)
        gs = fig.add_gridspec(2, 6, width_ratios=[2.6, .12, 1, 1, 1, 1], wspace=.04, hspace=.04,
                              left=.06, right=.995, bottom=.17, top=.86)
        ax = fig.add_subplot(gs[:, 0])
        bins = np.linspace(0, np.percentile(tok, 99.5), 31)
        ax.hist(np.clip(tok, 0, bins[-1]), bins=bins, density=True, color=bp.OURS, alpha=.85,
                edgecolor=rp.SURFACE, linewidth=.4)
        ax.axvline(tok.mean(), color=rp.INK, lw=.9, ls="--")
        ax.text(tok.mean(), ax.get_ylim()[1] * .97, " mean", va="top", ha="left", fontsize=7)
        ax.set_xlabel("high-resolution tokens per sample")
        ax.set_ylabel("density")
        ax.set_facecolor(rp.SURFACE)
        ax.grid(alpha=.2, lw=.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([])
        ax.set_title("PASTIS test split", loc="left", fontweight="bold", pad=6)
        for j, (img, lab_img) in enumerate(samples):
            for row, im in enumerate((img, lab_img)):
                a_ = fig.add_subplot(gs[row, 2 + j])
                a_.imshow(im, interpolation="nearest")
                a_.set_xticks([])
                a_.set_yticks([])
                for s in a_.spines.values():
                    s.set_linewidth(.4)
                if j == 0:
                    a_.set_ylabel(("S2 composite", "label")[row], fontsize=7)
        x0 = fig.axes[1].get_position().x0
        x1 = fig.axes[-1].get_position().x1
        fig.text((x0 + x1) / 2, .93, "fewer high-resolution tokens  $\\longrightarrow$  more",
                 ha="center", va="bottom")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, facecolor=rp.SURFACE, bbox_inches="tight", pad_inches=.02)
    INFO.parent.mkdir(parents=True, exist_ok=True)
    INFO.write_text(json.dumps(
        {"run": run, "tokens_per_crop": k, "mean_tokens": float(tok.mean()), "samples": info},
        indent=1))
    print(f"wrote {OUT}  (tokens per crop {k:.2f}, mean {tok.mean():.0f})")


if __name__ == "__main__":
    main()
