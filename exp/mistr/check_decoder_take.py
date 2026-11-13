"""decoder.take (index_select) against plain t[idx] on the decoder's real inputs: one training
batch (warm-up stage) per config, the readout's arguments captured, then forward + backward
through both versions. Outputs and the gradients of every float input must be EQUAL; prints the
decoder fwd+bwd time of each.

    python -m exp.mistr.check_decoder_take checkpoints/configs/final/<a>.json [...]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import set_attn, warmup_selector  # noqa: E402
from manyup.mistr import decoder as dec  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import load  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402
from manyup.mistr.selection import CoarsePass  # noqa: E402

NEW = dec.take


def old(t, idx):
    return t[idx]


def run(readout, args, kwargs, take, reps=5):
    dec.take = take
    leaves = [a.detach().clone().requires_grad_(True) if torch.is_tensor(a) and a.is_floating_point()
              else a for a in args]
    kw = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
    times = []
    for _ in range(reps):
        for a in leaves:
            if torch.is_tensor(a) and a.grad is not None:
                a.grad = None
        readout.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = readout(*leaves, **kw)
        out.float().square().mean().backward()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    grads = [a.grad for a in leaves if torch.is_tensor(a) and a.requires_grad]
    grads += [p.grad for p in readout.parameters() if p.grad is not None]
    return out.detach(), grads, min(times)


def one(path):
    cfg = load(path)
    task = TASKS[cfg.task]
    model = build_model(task, cfg).cuda()
    bs = cfg.train.batch_size or task.batch_size[16]
    b0 = next(iter(gpu_loader(task, "val", bs, 2, False)))
    build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    set_attn(model, cfg.train.warmup_attention)
    model.train()
    batch = next(iter(gpu_loader(task, "train", bs, 2, True)))
    sel = warmup_selector(cfg)(CoarsePass.from_batch(model, batch))
    got = {}
    h = model.readout.register_forward_pre_hook(
        lambda m, a, k: got.update(args=a, kwargs=k), with_kwargs=True)
    model(batch.ms, batch.ss, batch.season, batch.present, sel.plan, sel.logw)
    h.remove()
    o_old, g_old, t_old = run(model.readout, got["args"], got["kwargs"], old)
    o_new, g_new, t_new = run(model.readout, got["args"], got["kwargs"], NEW)
    dec.take = NEW
    same = torch.equal(o_old, o_new) and len(g_old) == len(g_new) and all(
        torch.equal(a, b) for a, b in zip(g_old, g_new))
    print(f"{cfg.name()}: output + {len(g_new)} grads {'EQUAL' if same else 'DIFFER'}; "
          f"decoder fwd+bwd {1000 * t_old:.0f} -> {1000 * t_new:.0f} ms", flush=True)
    return same


if __name__ == "__main__":
    ok = all([one(p) for p in sys.argv[1:]])
    print("ALL EQUAL" if ok else "SOME DIFFER")
