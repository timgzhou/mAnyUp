"""Reference outputs of the current code, to check a refactor (cleanup / rename) changes nothing.

For every task x arm (fixed seasonal ps16, fixed monthly ps8, MiSTR S16+S8 and S8+S4 at q_s 1/4,
the final recipe) it saves, self-contained, so a renamed code base can reload them:
    checkpoints/reference/<task>_batches.pt   the first val batches (GPU composites, on CPU)
    checkpoints/reference/<task>_<arm>.pt     config, model + selector weights (seeded init,
                                              val-fitted threshold), and on those batches: the
                                              prediction and coarse-pass prediction, the selected
                                              windows, crops, GMACs, one training-mode loss, the
                                              stage-1 picks (oracle, random)

    python -m exp.mistr.record_reference [--tasks ...] [--batches 2]

Weights are saved rather than re-derived from a seed: removing a module changes the RNG order.

Not bit-exact ACROSS processes: bf16 matmuls land in one of two rounding states per process
(cuBLAS kernel choice, 2026-11-13), which flips near-tied window picks. To compare two code
versions, record and check in one process: exp.mistr.compare_with_tag.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from exp.common.tasks import TASKS
from exp.mistr.train import measure_compute, set_attn, step, val_threshold, warmup_selector
from manyup.mistr.baselines import build_model, build_selector_for
from manyup.mistr.config import load
from manyup.mistr.data_cpu import Batch
from manyup.mistr.data import gpu_loader
from manyup.mistr.selection import CoarsePass

OUT = Path("checkpoints/reference")
FINAL = Path("checkpoints/configs/final")


def to(x, dev):
    """A Batch / sample / container with every tensor moved to dev, structure kept."""
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, Batch):
        return Batch(*(to(getattr(x, f), dev) for f in
                       ("ms", "ss", "season", "present", "target", "frac", "dates")))
    if isinstance(x, dict):
        return {k: to(v, dev) for k, v in x.items()}
    if hasattr(x, "_fields"):
        return type(x)(*(to(v, dev) for v in x))
    if isinstance(x, (list, tuple)):
        return type(x)(to(v, dev) for v in x)
    return x


def plan_tensors(plan):
    plans = plan if isinstance(plan, list) else [plan]
    return [{k: getattr(p, k).cpu() for k in ("b", "t", "y", "x", "py", "px")}
            | {"patch": p.patch} for p in plans]


def arms(task):
    """{arm: RunConfig}: the final configs in checkpoints/configs/final (either name format)."""
    pats = {"fixed_sea16": (f"fixed_{task}_S16Tsea_*_seed0_*.json", f"fixed_{task}_sea_ps16-ch*_seed0_*.json"),
            "fixed_mon8": (f"fixed_{task}_S8Tmon_*_seed0_*.json", f"fixed_{task}_mon_ps8-ch*_seed0_*.json"),
            "mistr_s16c8": (f"mistr_{task}_S16Tsea+S8Tmon_q25_woracle*_seed0_*.json",
                            f"mixres_{task}_ps16_quadg-skip-qs0.25-*-s1o*_n0_c8_seed0_*.json"),
            "mistr_s8c4": (f"mistr_{task}_S8Tsea+S4Tmon_q25_woracle*_seed0_*.json",
                           f"mixres_{task}_ps8_quadg-skip-qs0.25-*-s1o*_n0_c4_seed0_*.json")}
    out = {}
    for arm, globs in pats.items():
        f = next(p for g in globs for p in sorted(FINAL.glob(g)))
        out[arm] = load(f)
    return out


@torch.no_grad()
def record(task_name, arm, cfg, batches):
    task = TASKS[task_name]
    torch.manual_seed(0)
    model = build_model(task, cfg).cuda()
    gb = [to(b, "cuda") for b in batches]
    sel = build_selector_for(task, cfg, model, (gb[0].ms, gb[0].ss))
    val_threshold(model, sel, gb)                       # the threshold from these val batches
    set_attn(model, cfg.model.attention)
    model.eval()
    for m in sel.modules():
        m.eval()
    res = {"config": cfg.to_dict(), "name": cfg.name(),
           "model": {k: v.cpu() for k, v in model.state_dict().items()},
           "selector": [{k: v.cpu() for k, v in m.state_dict().items()} for m in sel.modules()],
           "batches": []}
    for b in gb:
        ctx = CoarsePass.from_batch(model, b)
        s = sel(ctx)
        logits, _, nc = step(model, sel, b)
        res["batches"].append({"prediction": logits.float().cpu(),
                               "coarse_prediction": ctx.out0.prediction.float().cpu(),
                               "windows": plan_tensors(s.plan), "crops": nc})
    res["compute"] = measure_compute(model, sel, gb, len(gb))
    if cfg.train.warmup != "none":                       # the warm-up's picks: oracle, random
        set_attn(model, cfg.train.warmup_attention)
        for kind, key in (("oracle", "stage1_label"), ("random", "stage1_random")):
            torch.manual_seed(0)
            o = warmup_selector(replace(cfg, train=replace(cfg.train, warmup=kind)))
            res[key] = plan_tensors(o(CoarsePass.from_batch(model, gb[0])).plan)
        set_attn(model, cfg.model.attention)
    # one training-mode forward (loss only: backward is not deterministic in bf16)
    model.train()
    torch.manual_seed(0)
    with torch.enable_grad():
        logits, aux, _ = step(model, sel, gb[0])
        loss = task.loss().cuda()(logits, gb[0].target.cuda())
    res["train_loss"] = float(loss) + (float(aux) if aux is not None else 0.0)
    torch.save(res, OUT / f"{task_name}_{arm}.pt")
    print(f"  {task_name:13s} {arm:12s} {cfg.name()[:60]:60s} crops {res['batches'][0]['crops']:5d} "
          f"gmacs {res['compute']['gmacs']:7.2f} train loss {res['train_loss']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+",
                    default=["pastis", "planteur", "biomassters", "yieldsat_raw"])
    ap.add_argument("--batches", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for t in a.tasks:
        task = TASKS[t]
        dl = gpu_loader(task, "val", task.batch_size[16], 4, False)
        batches = [to(b, "cpu") for _, b in zip(range(a.batches), dl)]
        torch.save(batches, OUT / f"{t}_batches.pt")
        for arm, cfg in arms(t).items():
            record(t, arm, cfg, batches)


if __name__ == "__main__":
    main()
