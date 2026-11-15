"""Run configs of the TerraMind space-only grid (appendix: MiSTR on another RSFM), one line per
run in scripts/slurm/main_result.sh's format: job, links, config file, run name, done.

Space-only: every token of a run comes from ONE series, seasonal composites (coarse_time season,
crop_time season) or monthly composites (coarse_time month); each selected window is re-encoded
at the step the decoder attends to most. The fixed models of the same series are the baseline.

    PASTIS      fixed S16-2, MiSTR S16+S8 ... S4+S2 at q 1/8, 1/4, 1/2 (season + month)
    others      season only: fixed S16-2, MiSTR S16+S8 ... S4+S2 at q 1/4, 1/2 (via --fixed_ps
                / --mistr_ps; GRID holds round 5)

    python -m exp.mistr.terramind_configs [--tasks ...] [--qs 0.25] [--kinds fixed mistr]
"""
import argparse
import json
import math
from pathlib import Path

from manyup.mistr.config import ModelConfig, RunConfig, SelectConfig, TrainConfig

BB = "terramind_tiny"
PAIRS = {16: (8, 0), 12: (12, 6), 8: (4, 0), 6: (6, 3), 4: (4, 2)}   # coarse -> (window, fine)
GRID = {   # task -> (fixed patches, MiSTR coarse patches)
    "pastis": ((16, 12, 8, 6, 4, 2), (16, 12, 8, 6, 4)),
    "planteur": ((16, 8), (16, 12)),
    "biomassters": ((16, 8), (16, 12)),
    "yieldsat_raw": ((16, 8), (16, 12)),
}
EPOCHS = {"biomassters": 20}
BATCH = {("fixed", 2, "month"): 16}     # (S2Tmon at 32 needs > 44 GB: L40S out of memory)
# hours per run, generous (links = ceil(1.5 h / 2.4); spare links exit at once). PASTIS from the
# TerraMind runs and smoke tests; the other datasets are data-bound, from their OlmoEarth runs
HOURS = {"pastis": {16: 1, 12: 1, 8: 1, 6: 1.5, 4: 3, 2: 4},
         "planteur": {16: 1, 12: 1, 8: 1.5, 6: 2, 4: 3, 2: 4},      # (TerraMind round 5: S16 .4 h)
         "biomassters": {16: 2, 12: 2, 8: 2.5, 6: 3, 4: 4.5, 2: 7},  # (round 5: S16 1.2 h, 20 ep)
         "yieldsat_raw": {16: 1, 12: 1, 8: 1.5, 6: 2, 4: 3, 2: 4}}   # (round 5: S16 .45 h)
MON_X = 2.0                              # monthly series: ~2-3x the tokens


def hours(task, ps, mistr, mon):
    h = HOURS[task][ps]
    return h * (MON_X if mon and (task == "pastis" or ps < 16) else 1) * (1.5 if mistr else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=list(GRID))
    ap.add_argument("--qs", nargs="+", type=float, default=[0.125, 0.25, 0.5])
    ap.add_argument("--kinds", nargs="+", default=["fixed", "mistr"])
    ap.add_argument("--series", nargs="+", default=["season", "month"])
    ap.add_argument("--fixed_ps", nargs="*", type=int, default=None, help="override GRID's")
    ap.add_argument("--mistr_ps", nargs="*", type=int, default=None, help="coarse patches")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--prefix", default="tm")
    ap.add_argument("--out", default="checkpoints/configs/final")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in a.tasks:
        ep = EPOCHS.get(t, 100)
        fixed_ps, mistr_ps = GRID[t]
        fixed_ps = fixed_ps if a.fixed_ps is None else a.fixed_ps
        mistr_ps = mistr_ps if a.mistr_ps is None else a.mistr_ps
        for ser in a.series:
            mon = ser == "month"
            runs = []
            if "fixed" in a.kinds:
                for ps in fixed_ps:
                    runs.append(("fixed", ps, None, RunConfig(
                        task=t, fixed=True,
                        model=ModelConfig(backbone=BB, coarse_patch=ps, coarse_time=ser),
                        train=TrainConfig(epochs=ep, batch_size=BATCH.get(("fixed", ps, ser))))))
            if "mistr" in a.kinds:
                for ps in mistr_ps:
                    win, fine = PAIRS[ps]
                    for q in a.qs:
                        n = round(q * math.ceil(64 / win) ** 2)    # warm-up windows (as fig 03)
                        runs.append(("mistr", ps, q, RunConfig(
                            task=t,
                            model=ModelConfig(backbone=BB, coarse_patch=ps, coarse_time=ser,
                                              crop_time=ser, window_px=win, fine_patch=fine),
                            select=SelectConfig(percentage=q),
                            train=TrainConfig(epochs=ep, warmup="oracle", warmup_epochs=ep // 2,
                                              warmup_windows=n, gpu_data=True))))
            for kind, ps, q, cfg in runs:
                if kind == "fixed":
                    cfg.train.gpu_data = True
                links = max(1, math.ceil(1.5 * hours(t, ps, kind == "mistr", mon) / 2.4))
                for sd in a.seeds:
                    cfg.train.seed = sd
                    cfg.check("")
                    name = cfg.name()
                    f = out / f"{name}.json"
                    f.write_text(json.dumps(cfg.to_dict()))
                    done = int(Path(f"checkpoints/{name}.pt").exists())
                    print(f"{a.prefix}_{name} {links} {f} {name} {done}")


if __name__ == "__main__":
    main()
