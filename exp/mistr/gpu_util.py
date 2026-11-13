"""How busy the GPU is in training, per config: train steps as exp.mistr.train runs them (MiSTR:
the warm-up stage, oracle windows + joint attention; fixed: the plain step), nvidia-smi's
utilization (share of time a kernel runs) sampled every 100 ms over the measured steps, and the
wall ms per step split into data wait vs the rest.

    python -m exp.mistr.gpu_util checkpoints/configs/final/<a>.json [...]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import set_attn, step, warmup_selector  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import load  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402

WARM, N = 8, 40


def one(path):
    cfg = load(path)
    task = TASKS[cfg.task]
    tc = cfg.train
    model = build_model(task, cfg).cuda()
    bs = tc.batch_size or task.batch_size[16]
    dl = gpu_loader(task, "train", bs, tc.num_workers, True)
    b0 = next(iter(gpu_loader(task, "val", bs, tc.num_workers, False)))
    sel = build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    if tc.warmup != "none" and tc.warmup_epochs:
        sel = warmup_selector(cfg)
        set_attn(model, tc.warmup_attention)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = task.loss().cuda()
    it = iter(dl)
    torch.cuda.reset_peak_memory_stats()
    wait = 0.0
    smi = None
    for i in range(WARM + N):
        if i == WARM:
            torch.cuda.synchronize()
            smi = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu",
                                    "--format=csv,noheader,nounits", "-lms", "100",
                                    "-i", str(torch.cuda.current_device())],
                                   stdout=subprocess.PIPE, text=True)
            t0 = time.perf_counter()
        a = time.perf_counter()
        batch = next(it)
        target = batch.target.cuda()
        if i >= WARM:
            wait += time.perf_counter() - a
        logits, aux, _ = step(model, sel, batch)
        loss = loss_fn(logits, target) + (aux if aux is not None else 0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    smi.terminate()
    u = [int(x) for x in smi.communicate()[0].split() if x.strip().isdigit()]
    u = u[2:] or u          # (the first samples straddle the start)
    print(f"{cfg.name():70s} {1000 * wall / N:6.0f} ms/step  {bs * N / wall:6.1f} samples/s  "
          f"data wait {100 * wait / wall:4.0f}%  GPU util mean {sum(u) / len(u):4.0f}%  "
          f"(median {sorted(u)[len(u) // 2]}%)  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    del model, opt, dl, it
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            one(p)
        except Exception as e:      # noqa: BLE001
            print(f"{p}: {type(e).__name__}: {str(e)[:80]}", flush=True)
            torch.cuda.empty_cache()
