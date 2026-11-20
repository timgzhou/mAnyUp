"""Selector gallery for the paper, round-1 checkpoints: the best-looking test tiles of each dataset
for round-1 MiSTR S8Tsea & S4Tmon (q 50 %, woracle, seed 0, val-refit threshold), chosen by
exp.viz.paper.selector_gallery's rules and drawn in exp.viz.selector_samples' layout (inputs |
coarse loss & uncertainty | label & coarse prediction || MiSTR prediction & change).

A tile qualifies (selector_gallery.qualifies) when >= 30 % of its pixels are labelled, 15-60 % of
its windows are picked, its window uncertainty ranks with its coarse window loss (Spearman >=
min_rho over windows > 50 % labelled), the picks split over seasons (largest season <= 75 %), the
chosen seasons avoid >= 20 % of a random season's extra loss ("saved"), MiSTR improves it, and no
S2 nodata (< -100) enters its monthly composites. Among those, by MiSTR's gain (classification:
pixel accuracy; regression: relative RMSE), with >= 2x as many improved as worsened pixels
(regression: |error| change > 0.1 target std); drawn: the first `top` with no washed-out season
(<= max_white of a used season's pixels near white) and, added here, no season input that is
mostly one constant value (BioMassters fill, <= 50 %). YieldSAT: only its used seasons drawn.

    source env_setup/env_olmo.sh && python -m exp.viz.selector_gallery_r1 \\
        [--tasks ...] [--top 6] [--max_tiles 4000] [--q 50] [--pair S8Tsea+S4Tmon]
YieldSAT used min_rho 0, max_white 0.5 in the old gallery (per-tile rho ~0): the default here too.

-> figures/selector_gallery_r1/<task>/<rank>_<tile>.png, ranking.txt (stats of every drawn tile)
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from exp.viz import selector_samples as S  # noqa: E402
from manyup.mistr.data_cpu import Collate, Paired  # noqa: E402

OUT = pathlib.Path("figures/selector_gallery_r1")
RULES = {"yieldsat_raw": (0.0, 0.5)}        # task -> (min_rho, max_white); default (0.3, 0.1)
TOL = 0.1


def stats(task, sel, r, item):
    cls = task.kind == "classification"
    ok = r["ok"]
    n_ok = int(ok.sum())
    cp = sel.window_px
    pool = lambda a: sel.pool(torch.as_tensor(a, dtype=torch.float32)[None], cp)[0].numpy()  # noqa: E731
    labw = pool(ok)
    if cls:
        r0, r1 = (r["pred0"] == r["target"]) & ok, (r["pred1"] == r["target"]) & ok
        better, worse = r1 & ~r0, r0 & ~r1
        gain = (r1.sum() - r0.sum()) / max(n_ok, 1)
    else:
        e0 = np.abs(r["pred0"] - np.nan_to_num(r["target"]))
        e1 = np.abs(r["pred1"] - np.nan_to_num(r["target"]))
        better, worse = (e1 < e0 - TOL) & ok, (e1 > e0 + TOL) & ok
        rm0 = np.sqrt((e0[ok] ** 2).mean()) if n_ok else np.nan
        rm1 = np.sqrt((e1[ok] ** 2).mean()) if n_ok else np.nan
        gain = 1 - rm1 / rm0 if n_ok and rm0 > 0 else np.nan
    wu, wl = pool(r["unc"]), pool(np.nan_to_num(r["loss0"])) / np.maximum(labw, 1e-6)
    wv = labw > 0.5
    rho = spearmanr(wu[wv], wl[wv])[0] if wv.sum() > 10 else np.nan
    chosen, used = r["chosen"], r["used"]
    picked = chosen >= 0
    sel_w = picked & wv
    cs = chosen[sel_w]
    NS = len(used)
    if len(cs):
        share = np.bincount(cs, minlength=NS) / len(cs)
        L = r["win_s"][:, sel_w].T.copy()                       # (n, NS)
        L[:, ~used] = np.nan
        mean_l, min_l = np.nanmean(L, 1), np.nanmin(L, 1)
        got = L[np.arange(len(cs)), cs]
        den = np.nansum(mean_l - min_l)
        saved = float(np.nansum(mean_l - got) / den) if den > 1e-6 else np.nan
        mixed = 1 - share.max()
    else:
        saved, mixed = np.nan, 0.0
    s2 = item[0].modalities["S2"].data
    return dict(labelled=n_ok / ok.size, picked=float(picked.mean()), rho=float(rho), mixed=float(mixed),
                saved=saved, gain=float(gain), better=int(better.sum()), worse=int(worse.sum()),
                nodata=bool((s2 < -100).any()))


def qualifies(s, min_rho):
    return (0.15 <= s["picked"] <= 0.6 and s["labelled"] >= 0.3 and np.isfinite(s["rho"])
            and s["rho"] >= min_rho and s["mixed"] >= 0.25 and np.isfinite(s["saved"])
            and s["saved"] >= 0.2 and np.isfinite(s["gain"]) and s["gain"] > 0 and not s["nodata"]
            and s["better"] >= 2 * max(s["worse"], 1))


def looks_clean(task, item, used, max_white):
    """No washed-out season (near-white share <= max_white) and no season input mostly one value."""
    se = item[1].modalities["S2"]
    rgb = S.rgb_fn(task, se)
    b4 = list(S.Paired_spec(task)["S2"].bands).index("B04")
    for s in np.nonzero(used)[0]:
        if (rgb(s) > 0.95).all(-1).mean() > max_white:
            return False
        b = se.data[s, b4].float().numpy().ravel()
        b = b[b != 0]
        if b.size and np.unique(b, return_counts=True)[1].max() / se.data[s, 0].numel() > 0.5:
            return False
    return True


def title_of(tname, cfg):
    m = cfg.model
    return (f"{S.NAMES[tname]}   |   MiSTR $S_{{{m.coarse_patch}}}T_{{sea}}$ & "
            f"$S_{{{m.window_px}}}T_{{mon}}$")


def multi_class(task, r):
    """classification: >= 2 crop classes labelled (not only background / void)"""
    if task.kind != "classification":
        return True
    t = r["target"][r["ok"]]
    return len(np.unique(t[t != 0])) >= 2


def redraw(tname, a, tiles):
    """Draw these tiles (ranking.txt order) again, no scan."""
    run = S.checkpoint(tname, a.q, a.pair)
    task, cfg, model, sel = S.build(run)
    ds = Paired(task, "test")
    S._SPEC[task.name] = ds.spec
    col = Collate(task)
    d = OUT / tname
    for k, tile in enumerate(tiles, 1):
        item = ds[ds.ds.index_of(tile)]
        r = S.compute(task, model, sel, col([item]))
        S.draw(task, r, tile, item[1].modalities["S2"], sel.window_px,
               sel.frame_lo(sel.window_px), title_of(tname, cfg),
               d / f"{k}_{tile.replace('@', '_')}.png", only_used=True,
               coarse=cfg.model.coarse_patch, stats_in_title=False)
    print(f"{tname}: redrew {len(tiles)}", flush=True)
    del model, sel
    torch.cuda.empty_cache()


# the appendix samples (chosen 2026-11-15 from this gallery; YieldSAT: the old gallery's tile 3,
# with select.input_mask on at test time, val threshold refit -- the trained model, no retraining)
PAPER = {"pastis": ("40304@r0c0", False), "planteur": ("1013@r64c64", False),
         "biomassters": ("e7d705ff@r64c0", False),
         "yieldsat_raw": ("Argentina_DUP1_farm22_field215_soybean_2024@r52c-15", True)}
PAPER_FILE = "16_MiSTR-selection-samples"     # one figure since 2026-11-15 (was 16-19, one each)
# rotated label at the left of each block (no title on top; the config is in the LaTeX caption)
SIDE = {"pastis": ("PASTIS", "crop-type segmentation"),
        "planteur": ("PLANTEUR", "crop-type segmentation"),
        "biomassters": ("BioMassters", "above-ground biomass regression"),
        "yieldsat_raw": ("YieldSAT", "crop yield regression")}


def paper_one(tname, a):
    """-> the draw() arguments for the chosen tile of tname (runs the model)."""
    from dataclasses import replace
    from exp.mistr.train import val_threshold
    from manyup.mistr.data import gpu_loader
    tile, mask = PAPER[tname]
    run = S.checkpoint(tname, a.q, a.pair)
    task, cfg, model, sel = S.build(run)
    if mask:                    # never pick windows without S2 input; refit as at test time
        sel.cfg = replace(sel.cfg, input_mask=True)
        val_threshold(model, sel, gpu_loader(task, "val", cfg.train.batch_size or task.batch_size[16],
                                             8, False))
    ds = Paired(task, "test")
    S._SPEC[task.name] = ds.spec
    item = ds[ds.ds.index_of(tile)]
    r = S.compute(task, model, sel, Collate(task)([item]))
    out = dict(task=task, r=r, tile=tile, seasons_s2=item[1].modalities["S2"], cp=sel.window_px,
               lo=sel.frame_lo(sel.window_px), coarse=cfg.model.coarse_patch)
    print(f"{tname}: {tile}, {run}", flush=True)
    del model, sel
    torch.cuda.empty_cache()
    return out


def paper(tasks, a):
    """figures/paper/16_MiSTR-selection-samples.pdf: one figure, one two-row block per dataset
    (rotated dataset label at the left; YieldSAT's 3 seasons keep the other columns aligned)."""
    import matplotlib.pyplot as plt
    blocks = [(t, paper_one(t, a)) for t in PAPER if t in tasks]
    with plt.rc_context({"pdf.fonttype": 42}):
        fig = plt.figure(figsize=(8.6, 2.65 * len(blocks)))
        for k, (sf, (t, b)) in enumerate(zip(fig.subfigures(len(blocks), 1, hspace=0.0), blocks)):
            S.draw(title="", path=None, only_used=True, stats_in_title=False, side=SIDE[t],
                   fig=sf, slots=4, key=k == 0, **b)
        out = pathlib.Path(f"figures/paper/{PAPER_FILE}.pdf")
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print(out, flush=True)


def ranked_tiles():
    """ranking.txt -> {task: [tile, ...]} in drawn order"""
    out, cur = {}, None
    for line in (OUT / "ranking.txt").read_text().splitlines():
        if line.startswith("== "):
            cur = line.split()[1]
            out[cur] = []
        elif cur and line[:1].isdigit():
            out[cur].append(line.split()[1])
    return out


def gallery(tname, a, log):
    torch.manual_seed(0)
    run = S.checkpoint(tname, a.q, a.pair)
    task, cfg, model, sel = S.build(run)
    ds = Paired(task, "test")
    S._SPEC[task.name] = ds.spec
    col = Collate(task)
    cp, lo = sel.window_px, sel.frame_lo(sel.window_px)
    min_rho, max_white = RULES.get(tname, (0.3, 0.1))
    idx = np.linspace(0, len(ds) - 1, min(a.max_tiles, len(ds))).round().astype(int)
    rows = []
    for k, i in enumerate(idx):
        item = ds[int(i)]
        r = S.compute(task, model, sel, col([item]))
        st = stats(task, sel, r, item)
        if qualifies(st, min_rho):
            rows.append((st["gain"], int(i), st))
        if k % 500 == 0:
            print(f"{tname}: {k}/{len(idx)} scanned, {len(rows)} qualify", flush=True)
    rows.sort(key=lambda x: -x[0])
    d = OUT / tname
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()
    log.write(f"== {tname} ({run}) min_rho {min_rho} max_white {max_white}: {len(idx)} tiles "
              f"scanned, {len(rows)} qualify\n")
    drawn = 0
    for gain, i, st in rows:
        if drawn == a.top:
            break
        item = ds[i]
        r = S.compute(task, model, sel, col([item]))
        if not multi_class(task, r) or not looks_clean(task, item, r["used"], max_white):
            continue
        tile = ds.ds.sample_id(i)
        drawn += 1
        path = d / f"{drawn}_{tile.replace('@', '_')}.png"
        S.draw(task, r, tile, item[1].modalities["S2"], cp, lo, title_of(tname, cfg), path,
               only_used=True, coarse=cfg.model.coarse_patch, stats_in_title=False)
        NS = len(r["used"])
        log.write(f"{drawn} {tile} gain {gain:+.3f} better/worse {st['better']}/{st['worse']} "
                  f"rho {st['rho']:.2f} picked {st['picked']:.2f} saved {st['saved']:.2f} "
                  f"labelled {st['labelled']:.2f} picks per season "
                  f"{[int((r['chosen'] == s).sum()) for s in range(NS)]}\n")
        log.flush()
    print(f"{tname}: drew {drawn} of {len(rows)} qualifying", flush=True)
    del model, sel
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=list(S.NAMES))
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--max_tiles", type=int, default=4000, help="evenly spaced test tiles per task")
    ap.add_argument("--q", default="50")
    ap.add_argument("--pair", default="S8Tsea+S4Tmon")
    ap.add_argument("--redraw", action="store_true", help="redraw ranking.txt's tiles, no scan")
    ap.add_argument("--paper", action="store_true", help="the chosen appendix tiles -> figures/paper/*.pdf")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.paper:
        paper(a.tasks, a)
        return
    if a.redraw:
        for t, tiles in ranked_tiles().items():
            if t in a.tasks:
                redraw(t, a, tiles)
        return
    rk = OUT / "ranking.txt"
    old = rk.read_text() if rk.exists() else ""
    keep = [b for b in old.split("== ")[1:] if b.split()[0] not in a.tasks]
    tmp = rk.with_suffix(".tmp")
    tmp.write_text("".join("== " + b for b in keep))
    tmp.replace(rk)                 # (an interrupted rescan never empties the other tasks' rankings)
    with open(rk, "a") as log:
        for t in a.tasks:
            gallery(t, a, log)


if __name__ == "__main__":
    main()
