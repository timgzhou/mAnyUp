"""Round 1 (the cleaned-up code, 2026-11-13 on) as it lands: accuracy vs inference GMACs per
sample on the test split, read ONLY from results/<task>/mistr.csv (no earlier rounds mixed in).

    python -m exp.viz.round1_tradeoff  -> figures/round1_tradeoff.png
    python -m exp.viz.round1_tradeoff --x ms  -> figures/round1_tradeoff_ms_all.png (all 4 datasets;
        the PASTIS + YieldSAT paper-style version is exp.viz.round1_throughput): x = measured GPU
        time per sample (exp.bench.mistr_throughput: L40S, data on the GPU, each run at its fastest
        batch size of 32 / 64 / 128 / 256) instead of
        GMACs; runs without a measurement are left out

    fixed      the fixed-resolution models, seasonal (dashed, squares) and monthly (solid,
               diamonds), one point per patch size
    MiSTR      one line per resolution pair through its budgets (q 1/8, 1/4, 1/2)
    baselines  each configuration at its best-val learning rate; vid-TLDR training-free hollow,
               fine-tuned filled
An understanding figure (PNG), not the paper's (exp.viz.datasets_tradeoff / baselines_params).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TASKS = {"pastis": ("PASTIS", "test mIoU (higher is better)", True),
         "planteur": ("PLANTEUR", "test mIoU (higher is better)", True),
         "biomassters": ("BioMassters", "test RMSE (lower is better)", False),
         "yieldsat_raw": ("YieldSAT", "test RMSE (lower is better)", False)}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# categorical slots in fixed order (dataviz reference palette, light)
COLOR = {"mistr": "#2a78d6", "apt": "#eb6834", "tldr": "#1baf7a", "anyup": "#eda100",
         "upa": "#e87ba4"}
CFG = ["baseline.method", "baseline.tokens", "baseline.upsampler", "baseline.space", "baseline.r",
       "baseline.keep", "baseline.scorer", "model.coarse_patch", "model.window_px",
       "train.head_only", "train.freeze_model"]
COST_KEY = [c for c in CFG if not c.startswith("train.")] + ["model.coarse_time", "task"]
X = "gmacs"         # or "ms" (main --x ms)


def load(task):
    p = Path(f"results/{task}/mistr.csv")
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p, low_memory=False)
    if "eval_percentage" in d:
        d = d[d.eval_percentage.isna()]
    if "model.backbone" in d:          # (the tiny round only: base runs are their own figure)
        d = d[d["model.backbone"].fillna("tiny") == "tiny"]
    from exp.viz.round1_main import round1_only, with_test_cost
    d = round1_only(d)      # (other experiments' fixed / MiSTR runs out: lr sweeps, _warm_
    #                         continuations, space-only crops, when-* selectors, ...)
    d = with_test_cost(d.drop_duplicates("run", keep="last"), task).assign(
        kind=lambda x: x.run.str.split("_").str[0])
    if X == "ms":       # the measured time per sample in the cost column (cost_on_test: as is)
        f = Path(f"results/{task}/throughput.csv")
        if not f.exists():
            return d.iloc[:0]
        t = pd.read_csv(f)          # (each run at its fastest batch size: max samples/s)
        t = t.groupby("run").samples_s.max()
        d = d.assign(gmacs=1000 / d.run.map(t), cost_on_test=True)
        d = d[d.gmacs.notna()]
    return d


def best_lr(b, higher):
    """One row per baseline configuration: its best-val learning rate."""
    if b.empty:
        return b
    cols = [c for c in CFG if c in b]
    b = b.assign(sel=b.val_primary.fillna(b.test_primary) * (1 if higher else -1))
    return b.sort_values("sel").groupby([b[c].astype(str) for c in cols], dropna=False).tail(1)


def panel(ax, task):
    name, ylab, higher = TASKS[task]
    d = load(task)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=.6, zorder=0)
    ax.set_xscale("log")
    ax.set_title(name, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("GMACs / sample" if X == "gmacs" else
                  "GPU ms / sample (L40S, best of batch 32-256)", fontsize=8, color=MUTED)
    ax.set_ylabel(ylab, fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    if d.empty:
        return []
    f = d[d.kind == "fixed"]
    for t, ls, mk, mfc, lab in (("season", "--", "s", SURFACE, "fixed, seasonal"),
                                ("month", "-", "D", INK, "fixed, monthly")):
        g = f[f["model.coarse_time"] == t].sort_values("gmacs")
        if len(g):
            ax.plot(g.gmacs, g.test_primary, ls, color=INK, lw=1, marker=mk, ms=4, mfc=mfc,
                    alpha=.7, zorder=2, label=lab)
            for _, r in g.iterrows():
                ax.annotate(f"S{int(r['model.coarse_patch'])}", (r.gmacs, r.test_primary),
                            fontsize=5.5, color=MUTED, xytext=(3, -7 if t == "season" else 3),
                            textcoords="offset points")
    m = d[d.kind == "mistr"]
    # cost on test (exp.viz.round1_main.mistr_cost: measured, or the trace corrected to the test
    # crop count -- the global threshold picks a different share there than on 4 val batches)
    from exp.viz.round1_main import mistr_cost
    m = m.assign(gmacs=[mistr_cost(r, d) for _, r in m.iterrows()])
    first = True
    m = m.assign(fine=m["model.fine_patch"].fillna(0).astype(int).where(
        m["model.fine_patch"].fillna(0).astype(int) > 0, m["model.window_px"].astype(int)))
    for (cp, wp), g in m.groupby(["model.coarse_patch", "fine"]):
        g = g.sort_values("gmacs")
        ax.plot(g.gmacs, g.test_primary, "-", color=COLOR["mistr"], lw=2, marker="o", ms=5,
                mec=SURFACE, mew=1, zorder=4, label="MiSTR" if first else None)
        first = False
        top = g.iloc[-1]
        ax.annotate(f"S{int(cp)}+S{int(wp)}", (top.gmacs, top.test_primary), fontsize=6,
                    color=INK, xytext=(4, 2), textcoords="offset points")
    b = d[d.kind.isin(["apt", "tldr", "upsample"])]
    if len(b) and X == "gmacs":   # a configuration's cost does not depend on its lr / batch: one measurement on
        key = [b[c].astype(str) for c in COST_KEY if c in b]       # test serves all its runs
        on = b[b.cost_on_test].assign(_k=pd.Series(zip(*key), index=b.index)[b.cost_on_test])
        m = on.groupby("_k").gmacs.mean()
        k = pd.Series(list(zip(*key)), index=b.index)
        hit = k.map(m)
        b = b.assign(gmacs=hit.fillna(b.gmacs), cost_on_test=b.cost_on_test | hit.notna())
    b = best_lr(b, higher)
    if len(b):
        up = b[b.kind == "upsample"]
        groups = (
            ("apt", b[b.kind == "apt"], "APT", "^", True),
            ("tldr", b[(b.kind == "tldr") & (b["train.freeze_model"].astype(str) == "True")],
             "vid-TLDR, training-free", "v", False),
            ("tldr", b[(b.kind == "tldr") & (b["train.freeze_model"].astype(str) != "True")],
             "vid-TLDR, fine-tuned", "v", True),
            ("anyup", up[(up["baseline.upsampler"] == "anyup")
                         & (up["train.head_only"].astype(str) != "True")], "AnyUp, fine-tuned", "P", True),
            ("upa", up[up["baseline.upsampler"] == "upa"], "Upsample Anything", "X", True),
        )
        for key, g, lab, mk, filled in groups:
            if len(g):
                ax.scatter(g.gmacs, g.test_primary, s=34, marker=mk, zorder=3, alpha=.85,
                           color=COLOR[key] if filled else SURFACE, edgecolors=COLOR[key],
                           linewidths=1.2, label=lab)
    if not higher:
        ax.invert_yaxis()       # better is up in every panel
    return ax.get_legend_handles_labels()


def main():
    global X
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", default="gmacs", choices=["gmacs", "ms"])
    X = ap.parse_args().x
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), facecolor=SURFACE)
    handles = {}
    for ax, task in zip(axes.flat, TASKS):
        h, lab = panel(ax, task)
        handles.update(dict(zip(lab, h)))
    order = ["MiSTR", "fixed, seasonal", "fixed, monthly", "APT", "vid-TLDR, training-free",
             "vid-TLDR, fine-tuned", "AnyUp, fine-tuned", "Upsample Anything"]
    keys = [k for k in order if k in handles]
    fig.legend([handles[k] for k in keys], keys, loc="lower center", ncol=len(keys), fontsize=8,
               frameon=False)
    fig.suptitle("Round 1 (new code), seed 0, runs finished so far — RMSE axes flipped: up is better",
                 fontsize=10, color=INK, x=.01, ha="left")
    fig.tight_layout(rect=(0, .04, 1, .97))
    out = Path("figures/round1_tradeoff.png" if X == "gmacs" else "figures/round1_tradeoff_ms_all.png")
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
