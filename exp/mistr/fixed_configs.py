"""Configs of the fixed-resolution baselines for the final round (2026-11-12): every fixed point
the paper figure draws (exp.viz.datasets_tradeoff: seasonal ps16-4, monthly ps16-6; YieldSAT
without seasonal ps4), trained by exp.mistr.train (RunConfig.fixed) with the final MiSTR's
model and schedule minus the crops: coarse head, no months prior, train.gpu_data, MiSTR's
epochs (100; BioMassters 20). Writes one JSON per run and prints
"<job name> <links> <config path> <run name> <done 0/1>" lines for scripts/slurm/main_result.sh
(KIND=fixed).

Chains are sized from the legacy run's hours (results/<task>/inject_fft.csv, its epochs) x the
epoch ratio x --hours_scale.

    python -m exp.mistr.fixed_configs [--tasks ...] [--seeds 0] [--hours_scale pastis=0.8 ...]
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from manyup.mistr.config import ModelConfig, RunConfig, TrainConfig, apply_overrides

SEASONAL = (16, 14, 12, 10, 8, 6, 4)
MONTHLY = (16, 14, 12, 10, 8, 6)
DROP: dict = {}     # (2026-11-13: every dataset gets every fixed point; the figure may still hide some)
EPOCHS = {"biomassters": 20}               # (MiSTR's; else 100)
LEGACY_EPOCHS = {"biomassters": 10}        # (the legacy fixed runs'; else 50)
TASKS = ("pastis", "planteur", "biomassters", "yieldsat_raw")


def legacy_hours(task: str, mon: bool, ps: int) -> float:
    name = (f"inject_fft_{task}_tiny_none_native_set{'_lrall' if mon else ''}"
            f"{'' if ps == 16 else f'_lrps{ps}'}_lr0.001_ep{LEGACY_EPOCHS.get(task, 50)}")
    d = pd.read_csv(f"results/{task}/inject_fft.csv", low_memory=False)
    h = d[d.run.astype(str).str.fullmatch(name + r"(_seed\d+)?")].hours
    if not len(h):
        raise SystemExit(f"{name}: no legacy row to size the chain from")
    return float(h.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--fams", nargs="+", default=["sea", "mon"])
    ap.add_argument("--patches", nargs="*", type=int, default=[], help="a subset (default all)")
    ap.add_argument("--hours_scale", nargs="*", default=[], help="task=factor")
    ap.add_argument("--prefix", default="fxfin")
    ap.add_argument("--out", default="checkpoints/configs/final")
    ap.add_argument("--override", nargs="*", default=[], help="dotted key=value, applied last")
    a = ap.parse_args()
    scale = {k: float(v) for k, v in (x.split("=") for x in a.hours_scale)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in a.tasks:
        base = t.removesuffix("_year")      # (*_year: T_year, sized and scheduled as its base task)
        ep = EPOCHS.get(base, 100)
        for fam in a.fams:
            mon = fam == "mon"
            for ps in MONTHLY if mon else SEASONAL:
                if ps in DROP.get((t, fam), ()) or (a.patches and ps not in a.patches):
                    continue
                hours = (legacy_hours(base, mon, ps) * ep / LEGACY_EPOCHS.get(base, 50)
                         * scale.get(t, 1.0))
                links = max(1, math.ceil(1.5 * hours / 2.4))
                for sd in a.seeds:
                    cfg = RunConfig(task=t, fixed=True,
                                    model=ModelConfig(coarse_patch=ps,
                                                      coarse_time="month" if mon else "season"),
                                    train=TrainConfig(epochs=ep, seed=sd))
                    cfg = apply_overrides(cfg, a.override) if a.override else cfg
                    cfg.check("")
                    name = cfg.name()
                    f = out / f"{name}.json"
                    f.write_text(json.dumps(cfg.to_dict()))
                    done = int(Path(f"checkpoints/{name}.pt").exists())
                    print(f"{a.prefix}_{t}_{fam}_ps{ps}_seed{sd} {links} {f} {name} {done}")


if __name__ == "__main__":
    main()
