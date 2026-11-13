"""Where a MiSTR training step spends its time (warm-up stage: oracle selector, joint attention),
for one or more final configs: wall ms per stage (data wait, coarse pass + selection, mixed
forward, backward + step) and the torch profiler's top ops.

    python -m exp.mistr.profile_train_step checkpoints/configs/final/<a>.json [<b>.json ...]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import set_attn, warmup_selector  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import load  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402
from manyup.mistr.selection import CoarsePass  # noqa: E402

N, SKIP = 25, 5


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def one(path):
    cfg = load(path)
    task = TASKS[cfg.task]
    tc = cfg.train
    model = build_model(task, cfg).cuda()
    bs = tc.batch_size or task.batch_size[16]
    dl = gpu_loader(task, "train", bs, tc.num_workers, True)
    b0 = next(iter(gpu_loader(task, "val", bs, tc.num_workers, False)))
    build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    oracle = warmup_selector(cfg)
    set_attn(model, tc.warmup_attention)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = task.loss().cuda()
    t = {k: 0.0 for k in ("data", "coarse+select", "split+forward", "backward+step")}
    crops = 0
    it = iter(dl)
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                              torch.profiler.ProfilerActivity.CUDA])
    for i in range(N):
        a = sync()
        batch = next(it)
        target = batch.target.cuda()
        b = sync()
        if i == SKIP:
            prof.start()
        sel = oracle(CoarsePass.from_batch(model, batch))
        c = sync()
        out = model(batch.ms, batch.ss, batch.season, batch.present, sel.plan, sel.logw)
        loss = loss_fn(out.prediction, target)
        d = sync()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        e = sync()
        if i >= SKIP:
            for k, v in zip(t, (b - a, c - b, d - c, e - d)):
                t[k] += v
            crops += sum(len(p) for p in sel.plan) if isinstance(sel.plan, list) else len(sel.plan)
    prof.stop()
    n = N - SKIP
    tot = sum(t.values())
    print(f"\n=== {cfg.name()}  batch {bs}: {1000 * tot / n:.0f} ms/step, "
          f"{bs * n / tot:.1f} samples/s, {crops / n / bs:.0f} windows/sample")
    for k, v in t.items():
        print(f"  {k:15s} {1000 * v / n:8.1f} ms")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        one(p)
