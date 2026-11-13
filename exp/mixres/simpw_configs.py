"""Configs of the simplified dedicated sweep, warm (plan C, 2026-11-05): for every plotted
dedicated MiSTR checkpoint (one run, cross_hr, seed 0; the paper figure's pairs x q_s 1/8, 1/4,
1/2) its own saved config with model.hr_type=false + model.months_prior=false (nht + npr; the crop
embedding is zeroed on load), stage 2 only, half the stage-2 epochs, warm from that checkpoint
(the simpw arm of scripts/slurm/mixres_simplify.sh). Writes one JSON per run and prints
"<job name> <links> <config path> <run name> <done 0/1>" lines for scripts/slurm/mixres_simpw.sh.
--scratch (the final paper round, 2026-11-06): the same rebuilt base config with nht + npr,
trained FROM SCRATCH with the full one-run schedule (oracle stage 1 + stage 2) at each --seeds
seed: the plotted dedicated recipe minus the crop embedding and the prior, nothing else changed.

    python -m exp.mixres.simpw_configs [--tasks ...] [--scratch --seeds 0 1 2] [--out ...]
"""
import argparse
import itertools
import json
import math
import re
from dataclasses import replace
from pathlib import Path

from exp.viz.datasets_tradeoff import PAIRS, QS
import pandas as pd

from exp.mixres.train import flat
from manyup.mixres.config import NOT_HASHED, RunConfig, apply_overrides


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
        cfg = apply_overrides(RunConfig(), o)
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
        if k not in r.index or pd.isna(r[k]) or k in NOT_HASHED:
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
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out")
    # the final round (2026-11-12): + model.coarse_head, + train.gpu_data, its own job prefix /
    # config folder, chains sized from the base hours x a per-task speed-up (e.g.
    # pastis=0.5), a subset of pairs / budgets, and tasks renamed (e.g. pastis=pastis_clean,
    # for the clean-data scoping runs)
    ap.add_argument("--coarse_head", action="store_true")
    ap.add_argument("--gpu_data", action="store_true")
    ap.add_argument("--prefix", default="mxss")
    ap.add_argument("--hours_scale", nargs="*", default=[], help="task=factor")
    ap.add_argument("--pairs", nargs="*", default=[], help="e.g. 16c8 8c4")
    ap.add_argument("--qs", nargs="*", type=float, default=[])
    ap.add_argument("--task_map", nargs="*", default=[], help="task=other_task")
    ap.add_argument("--override", nargs="*", default=[],
                    help="--scratch: dotted key=value applied last (ablation arms)")
    a = ap.parse_args()
    scale = {k: float(v) for k, v in (x.split("=") for x in a.hours_scale)}
    tmap = dict(x.split("=") for x in a.task_map)
    out = Path(a.out or ("checkpoints/configs/simps" if a.scratch else "checkpoints/configs/simpw"))
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in Path("checkpoints").glob("mixres_*.pt"))
    for t in a.tasks:
        for ps, geo in PAIRS:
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
                cfg = rebuild(t, ps, geo, q, base)
                if a.scratch:
                    # links from the base run's own hours: 2.4 usable h per link, 1.5 x for
                    # slow nodes (base runs took 2.2-14.7 h)
                    d = pd.read_csv(f"results/{t}/mixres.csv", low_memory=False)
                    hours = d[d.run == base].hours.iloc[-1] * scale.get(t, 1.0)
                    links = max(2, math.ceil(1.5 * hours / 2.4))
                    for sd in a.seeds:
                        c = replace(cfg, task=tmap.get(t, cfg.task),
                                    model=replace(cfg.model, hr_type=False, months_prior=False,
                                                  coarse_head=a.coarse_head),
                                    train=replace(cfg.train, seed=sd, gpu_data=a.gpu_data))
                        c = apply_overrides(c, a.override) if a.override else c
                        emit(out, c, f"{a.prefix}_{tmap.get(t, t)}_ps{ps}{geo}_qs{q:g}_seed{sd}",
                             links)
                    continue
                s2 = cfg.train.epochs - cfg.train.stage1_epochs
                cfg = replace(cfg, model=replace(cfg.model, hr_type=False, months_prior=False),
                              train=replace(cfg.train, epochs=s2 // 2, stage1_epochs=0,
                                            stage1_n=0, init_ckpt=base, seed=0))
                big = t == "planteur" or ps == 6       # (warm runs ~1/4 of the base hours)
                emit(out, cfg, f"mxsw_{t}_ps{ps}{geo}_qs{q:g}", 3 if big else 2)


def emit(out, cfg, job, links):
    name = cfg.name()
    f = out / f"{name}.json"
    f.write_text(json.dumps(cfg.to_dict()))
    done = int(Path(f"checkpoints/{name}.pt").exists())
    print(f"{job} {links} {f} {name} {done}")


if __name__ == "__main__":
    main()
