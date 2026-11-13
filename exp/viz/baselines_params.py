"""MiSTR against the published baselines: accuracy vs compute, marker area = parameters added to
the fixed model, the size each method has to store and train on top of it
-> figures/baselines_params{,_biomassters}.png, or both datasets in one figure, side by side
or stacked -> figures/paper/04_Baselines.pdf (paper) / figures/baselines_params_stack.png. Per configuration the learning rate with the
best val metric. A training-free method adds none: Upsample Anything's per-image kernels are
discarded after use and their cost is in its GMACs. Whatever falls past a break in the y axis
goes in a compressed strip, so the other methods keep their scale; RMSE runs downward, better is
always up. Left out: bilinear (the control), vid-TLDR's r .5,.25,.125 (PASTIS mIoU .10-.15) and
AnyUp's head-only arm (the joint one is better at the same cost).

    python -m exp.viz.baselines_params [pastis|biomassters|side|stack]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from exp.viz import datasets_tradeoff as dt  # noqa: E402
from exp.viz import res_pairs_tradeoff as rp  # noqa: E402

OURS = "#eb6834"
MISTR_ADDED = 193                       # the crop embedding (192) + the global entropy threshold
APT_ADDED = 184_897                     # (uses the crop embedding too)
ANYUP_NET = 878_080                     # the upsampler; AnyUp and Upsample Anything's features
#                                         add a pixel head, 192 -> one output per class
# base: the fixed model, encoder + head + readout (from the checkpoints, less the unused hr_type)
TASKS = {
    "pastis": dict(title="PASTIS", metric="test mIoU", outputs=19, base=7_141_889, lower=False,
                   ylim=(.40, .61), strip=(.26, .40), ticks={.3: "0.300", .35: "0.350"}),
    "biomassters": dict(title="BioMassters", metric="test RMSE", outputs=1, base=6_252_545,
                        lower=True, ylim=(41, 32.2), strip=(51, 41),
                        ticks={44: "44", 48: "48"}),
}


def count(n):
    return f"{round(n / 1000)}k" if n >= 1000 else f"{n}"


def amount(n, digits, base):
    """The parameters added and their share of the fixed model, "+185k, 2.6–3.0%". n, base: one
    per dataset (a range when they differ)."""
    n, base = ((n,), (base,)) if isinstance(base, int) else (n, base)
    counts = [count(x) for x in sorted(set(n))]
    shares = sorted({f"{x / b * 100:.{digits}f}" for x, b in zip(n, base)}, key=float)
    return f"+{'–'.join(counts).replace('k–', '–')}, {'–'.join(shares)}%"


def added(name, n, digits, base):
    """A legend label: the method and amount() in parentheses."""
    head, _, tail = name.partition(" (")
    return f"{head} ({tail + ', ' if tail else ''}{amount(n, digits, base)})"


COLOR = {"apt": "#2a78d6", "tldr": "#1baf7a", "anyup": "#eda100", "upa": "#e87ba4"}
NAMES = {"mistr": "MiSTR (ours)", "apt": "APT", "anyup": "AnyUp", "upa": "Upsample Anything",
         "tldr": "vid-TLDR", "sea": r"$S_{\text{Fixed-Res}}T_{\text{season}}$",
         "mon": r"$S_{\text{Fixed-Res}}T_{\text{month}}$"}


def labels(tasks):
    """The legend labels, one per method, over the datasets drawn."""
    t = [TASKS[x] for x in tasks]
    base, heads = [x["base"] for x in t], [(192 + 1) * x["outputs"] for x in t]
    return dict(mistr=added("MiSTR (ours", [MISTR_ADDED] * len(t), 3, base),
                apt=added("APT", [APT_ADDED] * len(t), 1, base),
                tldr=added("vid-TLDR", [0] * len(t), 0, base),
                anyup=added("AnyUp", [ANYUP_NET + h for h in heads], 1, base),
                upa=f"Upsample Anything (+0 to {count(max(heads))}, <0.1%)",
                sea="fixed resolution, seasonal", mon="fixed resolution, monthly")


AREA_FLOOR, AREA_MAX = 22, 330          # pt^2: a zero-parameter marker, AnyUp's
STAR = 95                                # pt^2, not to scale: area(193) is too small to read


def area(n, top):
    return AREA_FLOOR + n / top * (AREA_MAX - AREA_FLOOR)


def rows(d, fixed, lower):
    """The configuration's points: best-val lr per patch size and schedule."""
    for col, v in fixed.items():
        d = d[d[col].astype(str) == str(v)]
    d = d[d["baseline.r"].astype(str) != "0.5,0.25,0.125"]
    d = d.assign(sel=d.val_primary.fillna(d.test_primary) * (-1 if lower else 1))
    keys = ["model.lr_patch", "baseline.r", "baseline.keep"]
    return d.sort_values("sel").groupby(keys, dropna=False).tail(1)


def panel(fig, task, lab, top, label_x=.0):
    """One dataset into fig (a figure or subfigure): the main axes over a compressed strip.
    lab: labels(); top: the parameter count drawn at the largest area; label_x: the y label's
    position (None: constrained layout places it). -> (main, strip) axes."""
    t = TASKS[task]
    head = (192 + 1) * t["outputs"]
    anyup_added = ANYUP_NET + head
    # key, its rows' fixed values, parameters added, colour, legend label (None: same entry as the
    # one above). All circles: area compares across methods only within one shape.
    methods = (
        ({"baseline.method": "apt", "baseline.tokens": "seasons"}, APT_ADDED, COLOR["apt"], lab["apt"]),
        ({"baseline.method": "apt", "baseline.tokens": "months"}, APT_ADDED, COLOR["apt"], None),
        ({"baseline.method": "tldr"}, 0, COLOR["tldr"], lab["tldr"]),
        ({"baseline.method": "upsample", "baseline.upsampler": "anyup",
          "train.head_only": False}, anyup_added, COLOR["anyup"], lab["anyup"]),
        ({"baseline.method": "upsample", "baseline.upsampler": "upa",
          "baseline.space": "features"}, head, COLOR["upa"], lab["upa"]),
        ({"baseline.method": "upsample", "baseline.upsampler": "upa",
          "baseline.space": "predictions"}, 0, COLOR["upa"], None),
    )
    dt.XT = "-xhr"
    d = dt.rows(task)
    fx = dt.fixed(task, d)
    base = {p: x for f, p, x, _ in fx if f == "sea"}
    ax, low = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[5, 1], hspace=.05))
    ax.set_facecolor(rp.SURFACE)
    low.set_facecolor(rp.SURFACE)
    for fam, ls, mk, mfc in (("sea", "--", "s", rp.SURFACE), ("mon", "-", "D", rp.INK)):
        p = sorted((x, y) for f, _, x, y in fx if f == fam and x <= 170)
        ax.plot(*zip(*p), ls, color=rp.INK, lw=1, marker=mk, ms=3.5, mfc=mfc, alpha=.75, zorder=2,
                label=lab[fam])
    b = d[d["baseline.method"].notna()]
    for fixed, n, col, label in methods:
        r = rows(b, fixed, t["lower"])
        in_main = r.test_primary.between(*sorted(t["ylim"]))
        for a, q in ((ax, r[in_main]), (low, r[~in_main])):
            a.scatter(q.gmacs, q.test_primary, s=area(n, top), color=col, alpha=.45,
                      edgecolors=col, linewidths=1, zorder=3, clip_on=False,
                      label=label if a is ax else None)
    pts = dt.ours(d, task, 16, "one", base.get(16))
    pts += dt.ours(d, task, 8, "one", base.get(8))
    for ps, geo in dt.PAIRS:
        if (ps, geo) not in ((16, "c8"), (8, "c4")):
            pts += dt.sched_pair(d, task, ps, geo, base.get(ps))
    print(pd.DataFrame(sorted(pts), columns=["gmacs", "metric"]).round(3).to_string(index=False))
    ax.scatter(*zip(*pts), s=STAR, marker="*", color=OURS, edgecolors=rp.SURFACE, linewidths=.4,
               zorder=5, label=lab["mistr"])
    ax.set_xscale("log")
    ax.set_xlim(1.4, 200)
    low.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.set(ylim=t["ylim"], title=t["title"])
    low.set(ylim=t["strip"], xlabel="GMACs per sample")
    low.set_yticks(list(t["ticks"]), list(t["ticks"].values()))
    fig.supylabel(t["metric"], fontsize=11, **({} if label_x is None else {"x": label_x}))
    for a in (ax, low):
        a.minorticks_off()
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2, lw=.5)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    for a, y in ((ax, 0), (low, 1)):        # the y axis break
        a.plot([-.012, .012], [y - .012 * (1 + 4 * y), y + .012 * (1 + 4 * y)], color=rp.INK, lw=.8,
               transform=a.transAxes, clip_on=False)
    return ax, low


def legend(fig, ax, lab, ncol, order, title=None, boxed=True, **kw):
    """The method legend; order: lab keys, "" a blank slot (filled by column)."""
    h, names = ax.get_legend_handles_labels()
    by = dict(zip(names, h)) | {"": plt.Line2D([], [], alpha=0)}
    names = [lab.get(k, "") for k in order]
    leg = fig.legend([by[x] for x in names], names, frameon=boxed, ncol=ncol, fontsize=11,
                     fancybox=False, handlelength=1.6, handletextpad=.3, columnspacing=.7,
                     labelspacing=.45, borderaxespad=0, title=title, alignment="left",
                     title_fontproperties={"size": 11, "weight": "bold"}, **kw)
    leg.get_frame().set(edgecolor=rp.MUTED, facecolor="none", linewidth=.6)
    for t, x in zip(leg.legend_handles, names):
        if hasattr(t, "set_sizes"):
            t.set_sizes([75 if x == lab["mistr"] else 32])
    return leg


def param_key(fig, tasks, top, **kw):
    """Parameters added per method, each marker in its colour at the area drawn in the panels."""
    t = [TASKS[x] for x in tasks]
    base, heads = [x["base"] for x in t], [(192 + 1) * x["outputs"] for x in t]
    anyup = [ANYUP_NET + h for h in heads]
    rows = (("tldr", 0, amount([0] * len(t), 0, base)),                 # (ascending)
            ("mistr", MISTR_ADDED, amount([MISTR_ADDED] * len(t), 3, base)),
            ("upa", max(heads), f"+0 to {count(max(heads))}, <0.1%"),
            ("apt", APT_ADDED, amount([APT_ADDED] * len(t), 1, base)),
            ("anyup", max(anyup), amount(anyup, 1, base)))
    h = [plt.scatter([], [], s=STAR, marker="*", color=OURS, edgecolors=rp.SURFACE,
                     linewidths=.4) if k == "mistr" else
         plt.scatter([], [], s=area(n, top), color=COLOR[k], alpha=.45, edgecolors=COLOR[k],
                     linewidths=1) for k, n, _ in rows]
    leg = fig.legend(h, [x for _, _, x in rows], title="parameters added", frameon=False,
                     fontsize=11, fancybox=False, alignment="left", handlelength=1.6,
                     handletextpad=.3, labelspacing=.4, borderaxespad=0,
                     title_fontproperties={"size": 11, "weight": "bold"}, **kw)
    leg.get_frame().set(edgecolor=rp.MUTED, facecolor="none", linewidth=.6)
    return leg


def column(sub, legends, gap=.03):
    """Stack sub's legends top-down at its left edge, each under the last one's drawn box, the
    column centred vertically."""
    sub.figure.canvas.draw()
    hs = [leg.get_window_extent().transformed(sub.transSubfigure.inverted()).height
          for leg in legends]
    y = .5 + (sum(hs) + gap * (len(hs) - 1)) / 2
    for leg, h in zip(legends, hs):
        leg.set_bbox_to_anchor((0, y), transform=sub.transSubfigure)
        y -= h + gap


def size_key(where, top, anyup_label, boxed=False, **kw):
    """The marker-area key into where (axes or (sub)figure); kw: its placement."""
    key = [plt.scatter([], [], s=area(n, top), color="#8a8984", alpha=.45,
                       edgecolors="#8a8984") for n in (0, APT_ADDED, top)]
    key.insert(1, plt.scatter([], [], s=STAR, marker="*", color=OURS, edgecolors=rp.SURFACE,
                              linewidths=.4))
    leg = where.legend(key, ["0", f"{MISTR_ADDED}", count(APT_ADDED), anyup_label],
                       title="parameters added", ncol=2, frameon=boxed, fontsize=10,
                       fancybox=False, title_fontproperties={"size": 11, "weight": "bold"},
                       handletextpad=.5, columnspacing=1.1, labelspacing=.9, borderpad=.5,
                       **(kw or {"loc": "lower right"}))
    leg.get_frame().set(edgecolor=rp.MUTED, facecolor="none", linewidth=.6)


def save(fig, out, paper=False):
    """Paper figures -> figures/paper/<name>.pdf, the rest -> figures/<name>.png (never both)."""
    out = f"figures/paper/{out}.pdf" if paper else f"figures/{out}.png"
    fig.savefig(out, dpi=None if paper else 300, facecolor=rp.SURFACE, bbox_inches="tight",
                pad_inches=.02)
    print(f"wrote {out}")


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 11})


def single(task):
    """One dataset, half a column."""
    style()
    lab = labels([task])
    top = ANYUP_NET + (192 + 1) * TASKS[task]["outputs"]
    fig = plt.figure(figsize=(4.6, 4.9), facecolor=rp.SURFACE)
    ax, low = panel(fig, task, lab, top)
    # (filled by column: MiSTR alone on its row, the fixed models share the last)
    legend(fig, ax, lab, 2, ("mistr", "apt", "upa", "sea", "", "anyup", "tldr", "mon"),
           loc="upper center", bbox_to_anchor=(.45, -.78), bbox_transform=low.transAxes)
    size_key(ax, top, count(top))
    fig.tight_layout(pad=.2)
    save(fig, "baselines_params" + ("" if task == "pastis" else f"_{task}"))


def both(layout):
    """PASTIS and BioMassters in one figure with one legend: side (a full-width figure*; the
    methods, the fixed baselines and the parameters added, three titled unboxed legends in a
    column to the right of the panels) or stack (half a column, the size key in
    PASTIS). AnyUp's head differs by dataset (19 classes vs one output) so its marker is drawn
    at PASTIS' count, 882k."""
    style()
    tasks = ("pastis", "biomassters")
    lab = labels(tasks)
    top = ANYUP_NET + (192 + 1) * TASKS["pastis"]["outputs"]
    side = layout == "side"
    fig = plt.figure(figsize=(11.5, 3.5) if side else (4.6, 8.6), facecolor=rp.SURFACE,
                     layout="constrained")
    subs = (fig.subfigures(1, 3, wspace=.02, width_ratios=[1, 1, .62]) if side
            else fig.subfigures(2, 1, hspace=.03))
    if side:      # (the method names; the parameters go in their own key)
        lab = NAMES
    axes = []
    for sub, task in zip(subs, tasks):
        sub.set_facecolor(rp.SURFACE)
        axes.append(panel(sub, task, lab, top, label_x=None))
    if side:
        subs[2].set_facecolor(rp.SURFACE)
        order = ("mistr", "apt", "anyup", "upa", "tldr")
        column(subs[2], [legend(subs[2], axes[0][0], lab, 1, order, title="methods",
                                boxed=False, loc="upper left"),
                         legend(subs[2], axes[0][0], lab, 1, ("sea", "mon"), boxed=False,
                                title="fixed resolution baselines", loc="upper left"),
                         param_key(subs[2], tasks, top, loc="upper left")])
    else:
        legend(fig, axes[0][0], lab, 2, ("mistr", "apt", "upa", "sea", "", "anyup", "tldr",
                                         "mon"), loc="outside lower center")
        size_key(axes[0][0], top, "878–882k")
    save(fig, "04_Baselines" if side else f"baselines_params_{layout}", paper=side)   # (Overleaf name)


def main(which="pastis"):
    (both if which in ("side", "stack") else single)(which)


if __name__ == "__main__":
    main(*sys.argv[1:])
