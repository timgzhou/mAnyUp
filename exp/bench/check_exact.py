"""Bit-exactness of the inference fast path (manyup.mistr.FAST): in ONE process (bf16 results
differ across processes), each run's logits on the first test batches with FAST off, off again
(the in-process determinism), and on; every logit must be identical (torch.equal).

    python -m exp.bench.check_exact <run> [...]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import sys  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402

from exp.bench.mistr_throughput import load_run, on_gpu  # noqa: E402
from exp.mistr.train import set_attn, step, val_threshold  # noqa: E402
from manyup.mistr.baselines import build_selector_for  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402

import manyup.mistr as M  # noqa: E402


@torch.no_grad()
def logits(name, n=3, bs=16):
    ck, cfg, task, model = load_run(name)
    dl = gpu_loader(task, "test", bs, 8, False)
    bs_ = [on_gpu(b) for _, b in zip(range(n), dl)]
    sel = build_selector_for(task, cfg, model, (bs_[0].ms, bs_[0].ss))
    model.load_state_dict(ck["model"])
    nn.ModuleList(sel.modules()).load_state_dict(ck["selector"])
    for m in sel.modules():
        m.eval()
    set_attn(model, cfg.model.attention)
    val_threshold(model, sel, gpu_loader(task, "val", bs, 8, False), limit=4)
    out = {}
    for tag, fast in (("off", False), ("off2", False), ("on", True)):
        M.FAST = fast
        out[tag] = [step(model, sel, b)[0].float().cpu() for b in bs_]
    M.FAST = True
    return out


def cmp(a, b):
    same = all(torch.equal(x, y) for x, y in zip(a, b))
    return same, max(float((x - y).abs().max()) for x, y in zip(a, b))


def main():
    bad = 0
    for r in sys.argv[1:]:
        o = logits(r)
        det, d0 = cmp(o["off"], o["off2"])
        same, d = cmp(o["off"], o["on"])
        bad += not same
        print(f"{'EXACT' if same else 'DIFFERS'} {r} (max |diff| {d:.3g}; off vs off "
              f"{'identical' if det else f'differs {d0:.3g}'})", flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
