"""S4sea+S2mon q75 season-range run (0d6c2999) at lower budgets, plus the inference cost of a
fixed OlmoEarth-Tiny S4Tmon model (never trained by us; GMACs do not depend on the weights, so
the S4Tsea seed-0 weights are loaded into an S4Tmon config). -> results/pastis/s4s2_budget.csv

    python -m exp.release.s4s2_budget_eval
"""
from exp.common import olmo_bootstrap  # noqa: F401
import json  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import evaluate, set_attn, test_cost, val_threshold  # noqa: E402
from exp.olmoearth.train import _append  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import load  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402

RUN = "mistr_pastis_S4Tsea+S2Tmon-w4_q75_xset0-0.5-1_xdis_woracle50_ep100_seed0_0d6c2999"
FIXED = "fixed_pastis_S4Tsea_ep100_seed0_b557db7d"
GRID = [(q, tx) for q in (0.5, 0.3, 0.2, 0.1, 0.05) for tx in (0.0, 0.5, 1.0)]
OUT = Path("results/pastis/s4s2_budget.csv")


def setup(name, edit=None):
    ck = torch.load(f"checkpoints/{name}.pt", map_location="cpu", weights_only=False)
    c = ck["config"]
    if edit:
        edit(c)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(c, f)
    cfg = load(f.name)
    task = TASKS[cfg.task]
    model = build_model(task, cfg).cuda()
    bs = cfg.train.batch_size or task.batch_size[16]
    dl = {s: gpu_loader(task, s, bs, 8, False) for s in ("val", "test")}
    b0 = next(iter(dl["val"]))
    sel = build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    model.load_state_dict(ck["model"])
    nn.ModuleList(sel.modules()).load_state_dict(ck["selector"])
    set_attn(model, cfg.model.attention)
    return task, model, sel, dl, cfg


def main():
    def to_month(c):
        c["model"]["coarse_time"] = "month"
    task, model, sel, dl, cfg = setup(FIXED, to_month)
    print("fixed config:", cfg.name(), flush=True)
    c = test_cost(model, sel, dl["test"])
    print(f"FIXED S4Tmon cost: {c}", flush=True)
    _append(OUT, {"run": "S4Tmon_fixed_cost", "percentage": "", "extra_steps": "", **c})
    del model, sel, dl
    torch.cuda.empty_cache()

    task, model, sel, dl, cfg = setup(RUN)
    q0 = sel.cfg
    for q, tx in GRID:
        sel.cfg = replace(q0, percentage=q, extra_steps=tx)
        val_threshold(model, sel, dl["val"])
        t, crops = evaluate(model, sel, task, dl["test"])
        c = test_cost(model, sel, dl["test"])
        print(f"q {q} tx {tx}: test mIoU {t['miou']:.4f} | {crops:.0f} crops | "
              f"{c['gmacs_test']:.1f} GMACs | {c['tokens_per_block_test']:.0f} tok/block", flush=True)
        _append(OUT, {"run": RUN, "percentage": q, "extra_steps": tx, "crops": round(crops, 1),
                      **c, **{f"test_{k}": round(v, 5) for k, v in t.items()}})


if __name__ == "__main__":
    main()
