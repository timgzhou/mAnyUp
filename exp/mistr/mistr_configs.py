"""Configs of the final MiSTR runs (2026-11-12): every plotted MiSTR point (the paper figure's
resolution pairs x q 1/8, 1/4, 1/2, 4 datasets), each the pre-rename base run's recipe (rebuilt
with manyup.mistr.legacy_config from its launcher overrides, accepted only if it reproduces the
base checkpoint's name) converted to the current config and trained from scratch with the
paper's method: no type embedding, no months prior, coarse head (the current defaults), the
oracle warm-up for the base run's stage-1 epochs, GPU compositing. Writes one JSON per run and
prints "<job name> <links> <config path> <run name> <done 0/1>" lines for
scripts/slurm/mixres_final.sh; chains sized from the base run's hours x --hours_scale.

    python -m exp.mistr.mistr_configs [--tasks ...] [--seeds 0 1 2] [--override select.where=random]
"""
import argparse
import itertools
import json
import math
import re
from dataclasses import replace
from pathlib import Path

from exp.viz.datasets_tradeoff import PAIRS, QS
from exp.viz.spacetime_tradeoff import PAIR
import pandas as pd

from exp.mistr.train import flat
from manyup.mistr import legacy_config as L
from manyup.mistr.config import apply_overrides, from_legacy


QUAD = ["select.n=0", "select.loc_stride=none", "select.scorer=entropy", "select.allocator=top",
        "select.quadrant.lowspace=skip", "select.quadrant.mode=global",
        "select.quadrant.space=crop", "select.quadrant.rank=score", "select.quadrant.hs_ht=one",
        "select.quadrant.hs_lt=one", "select.quadrant.q_t=0.5", "model.attn=cross_hr"]


def rebuild(t, ps, geo, q, base):
    """The base run's config from the launchers' overrides (scripts/slurm/mixres_pairs.sh and
    its predecessors), accepted only if it reproduces the checkpoint's name (old checkpoints
    saved configs without fields added later, e.g. select.quadrant)."""
    c = re.match(r"c(\d+)(?:p(\d+))?", geo)
    cp, nw = int(c.group(1)), math.ceil(64 / int(c.group(1))) ** 2
    e = 10 if t == "biomassters" else 50
    geo_o = [f"task={t}", f"model.lr_patch={ps}", f"select.crop_px={cp}"] + (
        [f"model.crop_patch={c.group(2)}"] if c.group(2) else [])
    for bs, attn, n in itertools.product((None, 32, 16, 8), ("joint", None),
                                         (round(q * nw), int(q * nw))):
        o = geo_o + QUAD + [f"select.quadrant.q_s={q}", f"train.epochs={2 * e}",
                            f"train.stage1_epochs={e}", f"train.stage1_n={n}", "train.seed=0"]
        o += ([f"train.batch_size={bs}"] if bs else []) + (
            [f"train.stage1_attn={attn}"] if attn else [])
        cfg = L.apply_overrides(L.RunConfig(), o)
        if cfg.name() == base or same_as_row(t, base, cfg):
            return cfg
    raise SystemExit(f"{base}: no launcher override set reproduces it")


def same_as_row(t, base, cfg) -> bool:
    """cfg equals the base run's results row on every field the row records (a run named under
    an older hash scheme: fields added since are empty there and at their defaults here)."""
    d = pd.read_csv(f"results/{t}/mixres.csv", low_memory=False)
    r = d[d.run == base]
    if not len(r):
        return False
    r = r.iloc[-1]
    for k, v in flat(cfg.to_dict()).items():
        if k not in r.index or pd.isna(r[k]) or k in L.NOT_HASHED:
            continue
        try:
            if float(r[k]) == float(v):
                continue
        except (TypeError, ValueError):
            pass
        if str(r[k]) != str(v):
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+",
                    default=["pastis", "planteur", "biomassters", "yieldsat_raw"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out", default="checkpoints/configs/final")
    ap.add_argument("--prefix", default="mxfin")
    ap.add_argument("--hours_scale", nargs="*", default=[], help="task=factor (the speed-up)")
    ap.add_argument("--pairs", nargs="*", default=[],
                    help="e.g. 16c8 8c4; any key of PAIR (4c4p2 too), not only the plotted PAIRS")
    ap.add_argument("--qs", nargs="*", type=float, default=[])
    ap.add_argument("--task_map", nargs="*", default=[], help="task=other_task")
    ap.add_argument("--override", nargs="*", default=[],
                    help="dotted key=value of the current config, applied last (ablation arms)")
    a = ap.parse_args()
    scale = {k: float(v) for k, v in (x.split("=") for x in a.hours_scale)}
    tmap = dict(x.split("=") for x in a.task_map)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in Path("checkpoints").glob("mixres_*.pt"))
    for t in a.tasks:
        for ps, geo in (PAIR if a.pairs else PAIRS):
            if a.pairs and f"{ps}{geo}" not in a.pairs:
                continue
            for q in QS:
                if a.qs and q not in a.qs:
                    continue
                pat = re.compile(rf"^mixres_{t}_ps{ps}_quadg-skip-qs{q:g}-qt0\.5-hhone-crop-score"
                                 rf"-xhr-s1o\d+_n0_{geo}_seed0_[0-9a-f]+\.pt$")
                hits = [n for n in names if pat.match(n)]
                if len(hits) != 1:
                    raise SystemExit(f"{t} ps{ps} {geo} q{q}: {len(hits)} base checkpoints {hits}")
                base = hits[0][:-3]
                old = rebuild(t, ps, geo, q, base)
                # links from the base run's own hours: 2.4 usable h per link, 1.5 x for slow nodes
                d = pd.read_csv(f"results/{t}/mixres.csv", low_memory=False)
                hours = d[d.run == base].hours.iloc[-1] * scale.get(t, 1.0)
                links = max(1, math.ceil(1.5 * hours / 2.4))
                old = replace(old, task=tmap.get(t, old.task),
                              model=replace(old.model, hr_type=False, months_prior=False,
                                            coarse_head=True),
                              train=replace(old.train, gpu_data=True))
                for sd in a.seeds:
                    c = from_legacy(replace(old, train=replace(old.train, seed=sd)))
                    c = apply_overrides(c, a.override) if a.override else c
                    emit(out, c, f"{a.prefix}_{tmap.get(t, t)}_ps{ps}{geo}_qs{q:g}_seed{sd}", links)


def emit(out, cfg, job, links):
    name = cfg.name()
    f = out / f"{name}.json"
    f.write_text(json.dumps(cfg.to_dict()))
    done = int(Path(f"checkpoints/{name}.pt").exists())
    print(f"{job} {links} {f} {name} {done}")


if __name__ == "__main__":
    main()
