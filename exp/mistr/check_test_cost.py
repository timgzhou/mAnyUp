"""Inference GMACs of trained runs measured on the WHOLE test split (the threshold refit on val as
at test time), against what training recorded (4 val batches) and the figure's test-cost
correction (exp.viz.datasets_tradeoff.test_cost: the traced cost per crop x the test crops).

    python -m exp.mistr.check_test_cost <run name> [...]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import sys  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import measure_compute, set_attn, val_threshold  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import RunConfig  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402


def one(name):
    ck = torch.load(f"checkpoints/{name}.pt", map_location="cpu", weights_only=False)
    cfg = RunConfig.from_dict(ck["config"]) if hasattr(RunConfig, "from_dict") else None
    if cfg is None:
        from manyup.mistr.config import load
        import json, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(ck["config"], f)
        cfg = load(f.name)
    task = TASKS[cfg.task]
    model = build_model(task, cfg).cuda()
    bs = cfg.train.batch_size or task.batch_size[16]
    dl = {s: gpu_loader(task, s, bs, 8, False) for s in ("val", "test")}
    b0 = next(iter(dl["val"]))
    sel = build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    nets = nn.ModuleList(sel.modules())
    model.load_state_dict(ck["model"])
    nets.load_state_dict(ck["selector"])
    set_attn(model, cfg.model.attention)
    val_threshold(model, sel, dl["val"])
    rec = pd.read_csv(f"results/{cfg.task}/mistr.csv", low_memory=False)
    rec = rec[(rec.run == name) & rec.get("eval_percentage", pd.Series(index=rec.index)).isna()].iloc[-1]
    out = {"recorded (4 val batches)": rec.gmacs}
    for split, nb in (("val", 4), ("val", 10**9), ("test", 10**9)):
        c = measure_compute(model, sel, dl[split], nb)
        out[f"{split} {'4 batches' if nb == 4 else 'all'}"] = c["gmacs"]
        if split == "test" and nb > 4:
            crops_test = c["compute_crops_per_sample"]
    print(f"{name}: " + " | ".join(f"{k} {v:.3f}" for k, v in out.items())
          + f" | test crops/sample {crops_test} (recorded {rec.test_crops_per_sample})", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        one(n)
