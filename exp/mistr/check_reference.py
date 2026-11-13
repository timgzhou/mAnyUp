"""Check the code against the reference outputs of exp.mistr.record_reference: the same
weights, thresholds and batches must give the same prediction, coarse-pass prediction, selected
windows, crops, GMACs, training loss and stage-1 picks. Run after every refactor step.

    python -m exp.mistr.check_reference [--tasks ...] [--arms ...] [--atol 0] [--loss_tol 1e-4]

On the unchanged code (2026-11-12) every output is bit-exact (atol 0); only the training-mode
loss moves in its last digits (bf16 training-mode nondeterminism), hence loss_tol.

A refactor that renames config fields or model keys adds the translation to `translate` (old
reference -> current names); nothing else here should need to change.

Not bit-exact ACROSS processes: bf16 matmuls land in one of two rounding states per process
(cuBLAS kernel choice, 2026-11-13), which flips near-tied window picks. To compare two code
versions, record and check in one process: exp.mistr.compare_with_tag.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

from exp.common.tasks import TASKS
from exp.mistr.record_reference import OUT, plan_tensors, to
from exp.mistr.train import measure_compute, set_attn, step, warmup_selector
from manyup.mistr.baselines import build_model, build_selector_for
from manyup.mistr.config import load
from manyup.mistr.selection import CoarsePass


class _Renamed:
    """A pickle module for torch.load that finds classes saved under the pre-rename module
    paths (the reference batches pickle manyup.mixres.data.Batch)."""
    import pickle as _p

    MOVED = {"manyup.mixres.data": "manyup.mistr.data_cpu", "manyup.mixres.plan": "manyup.mistr.windows"}

    class Unpickler(_p.Unpickler):
        def find_class(self, module, name):
            module = _Renamed.MOVED.get(module, module.replace("manyup.mixres", "manyup.mistr"))
            return super().find_class(module, name)

    load = _p.load
    loads = _p.loads


def load_old(path):
    """torch.load of a file pickled by the pre-rename code."""
    return torch.load(path, weights_only=False, pickle_module=_Renamed)


def translate(ref: dict) -> dict:
    """Old reference -> the current code's config keys and state-dict keys.
    cleanup (2026-11-13): the threshold state no longer keeps the time-entropy table tab_t."""
    ref["selector"] = [{k: v for k, v in sd.items() if k != "tab_t"} for sd in ref["selector"]]
    return ref


def same_windows(a, b) -> bool:
    """The same non-empty plan groups (the model drops empty groups before encoding)."""
    a, b = [p for p in a if len(p["b"])], [p for p in b if len(p["b"])]
    return len(a) == len(b) and all(
        x["patch"] == y["patch"] and all(torch.equal(x[k], y[k]) for k in ("b", "t", "y", "x",
                                                                          "py", "px"))
        for x, y in zip(a, b))


@torch.no_grad()
def check(path: Path, batches, atol: float, loss_tol: float) -> list[str]:
    ref = translate(load_old(path))
    cfg = load(ref["config"])           # (a pre-rename config is converted)
    task = TASKS[cfg.task]
    bad = []
    if "lr_patch" not in ref["config"]["model"] and cfg.name() != ref["name"]:
        bad.append(f"run name {cfg.name()} != {ref['name']}")
    model = build_model(task, cfg).cuda()
    model.load_state_dict(ref["model"])
    gb = [to(b, "cuda") for b in batches]
    sel = build_selector_for(task, cfg, model, (gb[0].ms, gb[0].ss))
    for m, sd in zip(sel.modules(), ref["selector"]):
        m.load_state_dict(sd)
    set_attn(model, cfg.model.attention)
    model.eval()
    for m in sel.modules():
        m.eval()
    for i, (b, r) in enumerate(zip(gb, ref["batches"])):
        ctx = CoarsePass.from_batch(model, b)
        s = sel(ctx)
        logits, _, nc = step(model, sel, b)
        for k, v in (("prediction", logits), ("coarse_prediction", ctx.out0.prediction)):
            d = (v.float().cpu() - r[k]).abs().max().item()
            if d > atol:
                bad.append(f"batch {i} {k}: max diff {d:.2e}")
        if not same_windows(plan_tensors(s.plan), r["windows"]):
            bad.append(f"batch {i} windows differ ({nc} vs {r['crops']} crops)")
    c = measure_compute(model, sel, gb, len(gb))
    # GMACs may only drop, by < 0.5%: the cleanup removed selector work nothing read (2026-11-13:
    # the regression selectors' doubled season maps; 2.358 -> 2.355 on BioMassters S16+S8)
    g, g0 = c["gmacs"], ref["compute"]["gmacs"]
    if not (g0 * 0.995 <= g <= g0):
        bad.append(f"gmacs {g} vs {g0}")
    if cfg.train.warmup != "none":       # the warm-up's picks (recorded as stage1_label / _random)
        set_attn(model, cfg.train.warmup_attention)
        for kind, key in (("oracle", "stage1_label"), ("random", "stage1_random")):
            torch.manual_seed(0)
            o = warmup_selector(replace(cfg, train=replace(cfg.train, warmup=kind)))
            if not same_windows(plan_tensors(o(CoarsePass.from_batch(model, gb[0])).plan),
                                ref[key]):
                bad.append(f"warm-up {kind} picks differ")
        set_attn(model, cfg.model.attention)
    model.train()
    torch.manual_seed(0)
    with torch.enable_grad():
        logits, aux, _ = step(model, sel, gb[0])
        loss = float(task.loss().cuda()(logits, gb[0].target.cuda())) + (
            float(aux) if aux is not None else 0.0)
    if abs(loss - ref["train_loss"]) > loss_tol:
        bad.append(f"train loss {loss:.5f} != {ref['train_loss']:.5f}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+",
                    default=["pastis", "planteur", "biomassters", "yieldsat_raw"])
    ap.add_argument("--arms", nargs="+",
                    default=["fixed_sea16", "fixed_mon8", "mistr_s16c8", "mistr_s8c4"])
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--loss_tol", type=float, default=1e-4)
    a = ap.parse_args()
    n_bad = 0
    for t in a.tasks:
        batches = load_old(OUT / f"{t}_batches.pt")
        for arm in a.arms:
            bad = check(OUT / f"{t}_{arm}.pt", batches, a.atol, a.loss_tol)
            n_bad += bool(bad)
            print(f"  {'ok ' if not bad else 'BAD'}  {t:13s} {arm:12s} {'; '.join(bad)}",
                  flush=True)
    print("ALL MATCH" if not n_bad else f"{n_bad} DIFFER")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
