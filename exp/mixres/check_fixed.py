"""The legacy fixed-resolution checkpoints (exp.upsamplers.finetune_inject --selector none
--readout native_set [--lr_steps all]) evaluated by the new code (RunConfig.fixed, model.month_tokens
for the monthly ones): the test metric should equal the one the legacy run recorded in
results/<task>/inject_fft.csv, up to bf16 noise (the legacy code lands in one of two bf16
numeric states per process, ~1e-4 on full-split metrics; exp/mixres/check_equiv).

    python -m exp.mixres.check_fixed [--tasks pastis ...] [--seeds 0] [--tol 2e-3] [--limit N]

The legacy models have the 16 px head and the readout's months prior: checked with
coarse_head=False, months_prior=True. One line per checkpoint; exits 1 if any differs.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import torch

from exp.common.tasks import TASKS
from exp.mixres.train import evaluate
from manyup.mixres.baselines import build_model, build_selector_for
from manyup.mixres.config import ModelConfig, RunConfig, TrainConfig
from manyup.mixres.gpu_data import gpu_loader
from manyup.mixres.model import load_legacy

EPOCHS = {"pastis": 50, "planteur": 50, "biomassters": 10, "yieldsat_raw": 50}
PAT = re.compile(r"inject_fft_(?P<task>.+)_tiny_none_native_set(?P<mon>_lrall)?"
                 r"(?:_lrps(?P<ps>\d+))?_lr0\.001_ep(?P<ep>\d+)(?:_seed(?P<seed>\d+))?\.pt$")


def checkpoints(tasks, seeds):
    """[(task, monthly, patch, seed, checkpoint name)] of the legacy fixed runs on disk."""
    out = []
    for f in sorted(Path("checkpoints").glob("inject_fft_*_tiny_none_native_set*.pt")):
        m = PAT.match(f.name)
        if not m or m["task"] not in tasks or int(m["ep"]) != EPOCHS[m["task"]]:
            continue
        seed = int(m["seed"] or 0)
        if seed in seeds:
            out.append((m["task"], bool(m["mon"]), int(m["ps"] or 16), seed, f.stem))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(EPOCHS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--patches", nargs="*", type=int, default=[], help="a subset (default all)")
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=0, help="test batches (0: the whole split)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    bad, csv, dls = 0, {}, {}
    for task_name, mon, ps, seed, ck in checkpoints(a.tasks, a.seeds):
        if a.patches and ps not in a.patches:
            continue
        task = TASKS[task_name]
        if task_name not in csv:
            csv[task_name] = pd.read_csv(f"results/{task_name}/inject_fft.csv", low_memory=False)
        rows = csv[task_name][csv[task_name]["run"] == ck]
        if rows.empty:
            print(f"  -    {ck}: no CSV row")
            continue
        ref = float(rows.iloc[-1]["test_primary"])
        if ps not in (16, 14, 12, 10, 8, 6, 4):
            print(f"  -    {ck}: patch {ps} not in the new model")
            continue
        cfg = RunConfig(task=task_name, fixed=True,
                        model=ModelConfig(lr_patch=ps, month_tokens=mon, months_prior=True),
                        train=TrainConfig(gpu_data=True))
        cfg.check(task.kind)
        torch.manual_seed(0)
        model = build_model(task, cfg).cuda()
        unused = load_legacy(model, ck)
        bs = task.batch_size[16]
        if task_name not in dls:
            dls[task_name] = gpu_loader(task, "test", bs, a.workers, False)
        dl = dls[task_name]
        b0 = next(iter(dl))
        sel = build_selector_for(task, cfg, model, (b0.ms, b0.ss))
        res, crops = evaluate(model, sel, task, dl, a.limit)
        d = res["primary"] - ref
        ok = abs(d) <= a.tol or a.limit
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'}  {task_name:13s} {'mon' if mon else 'sea'} ps{ps:<2d} "
              f"seed{seed}: new {res['primary']:.4f} legacy {ref:.4f} (diff {d:+.4f}), "
              f"{crops:.0f} crops, {len(unused)} unused legacy keys", flush=True)
        del model
        torch.cuda.empty_cache()
    print("ALL MATCH" if not bad else f"{bad} DIFFER")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
