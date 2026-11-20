"""Configs of the App. B selector tables under the round-1 protocol (appendix item 2/4, 2026-11-18):
PASTIS, S16+S8 and S8+S4, seeds 0 1 2. Every run splits fig 03's recipe in two: a stage-1-only
run (the label-oracle warm-up, 50 epochs, last epoch saved; selector-independent, so shared) and
stage-2 runs warm-started from it (50 epochs, the selector under test, init_from = stage 1;
init_from = fig 03's restart at epoch 50: no freeze, backbone at lr x 0.1, fresh optimizer).

  where (tab:selector):      where random / grid, when attention, q 1/8 1/4 1/2
  when  (tab:time-selector): when random / entropy / grid, where uncertainty, q 1/4
  check (seed 0):            the method itself (fig 03's config) from the shared stage 1
Rows reused, not rerun: the method = fig 03 MiSTR, "no HR" = fig 03 fixed S16Tsea / S8Tsea.

Prints "<kind> <job name> <config path> <run name> <done 0/1> <stage-1 job name>" lines for
scripts/slurm/selector_tables.sh (stage-1 lines first; their own field 6 is "-").
    python -m exp.mistr.selector_tables_configs [--seeds 0 1 2]
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from manyup.mistr.config import RunConfig, apply_overrides, load

PAIRS = {"16c8": (16, 8), "8c4": (8, 4)}
QS = (0.125, 0.25, 0.5)
OUT = Path("checkpoints/configs/selector_tables")


def base(pair: str, q: float, seed: int) -> RunConfig:
    """Fig 03's round-1 config of this cell (checkpoints/configs/final, from mistr_configs)."""
    cp, w = PAIRS[pair]
    hits = [p for p in Path("checkpoints/configs/final").glob(
        f"mistr_pastis_S{cp}Tsea+S{w}Tmon_q{100 * q:g}_woracle50_ep100_seed{seed}_*.json")]
    cfgs = [load(p) for p in hits]
    cfgs = [c for c, p in zip(cfgs, hits) if c.name() == p.stem
            and c.train.warmup_attention == "joint"]          # (not the one-way warm-up pilot)
    if len(cfgs) != 1:
        raise SystemExit(f"{pair} q{q} seed{seed}: {len(cfgs)} fig 03 configs")
    return cfgs[0]


def emit(kind, job, cfg, dep="-"):
    OUT.mkdir(parents=True, exist_ok=True)
    name = cfg.name()
    f = OUT / f"{name}.json"
    f.write_text(json.dumps(cfg.to_dict()))
    done = int(Path(f"checkpoints/{name}.pt").exists())
    print(f"{kind} {job} {f} {name} {done} {dep}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    arms = []      # (pair, q, seed, tag, overrides)
    for seed in a.seeds:
        for pair in PAIRS:
            for q in QS:
                for where in ("random", "grid"):
                    arms.append((pair, q, seed, f"where-{where}", [f"select.where={where}"]))
            for when in ("random", "entropy", "grid"):
                arms.append((pair, 0.25, seed, f"when-{when}", [f"select.when={when}"]))
            if seed == 0:
                for q in QS:
                    arms.append((pair, q, seed, "check", []))
    stage1 = {}
    for pair, q, seed, _, _ in arms:
        if (pair, q, seed) in stage1:
            continue
        b = base(pair, q, seed)
        s1 = replace(b, train=replace(b.train, epochs=b.train.warmup_epochs))   # stage 1 only
        job = f"sbs1_{pair}_q{q:g}_seed{seed}"
        stage1[(pair, q, seed)] = (job, s1.name())
        emit("stage1", job, s1)
    for pair, q, seed, tag, o in arms:
        b = base(pair, q, seed)
        job1, name1 = stage1[(pair, q, seed)]
        s2 = replace(b, train=replace(b.train, epochs=b.train.epochs - b.train.warmup_epochs,
                                      warmup="none", warmup_epochs=0, warmup_windows=0,
                                      init_from=name1))     # (a bare run name)
        s2 = apply_overrides(s2, o) if o else s2
        emit("stage2", f"sbs2_{pair}_q{q:g}_{tag}_seed{seed}", s2, job1)


if __name__ == "__main__":
    main()
