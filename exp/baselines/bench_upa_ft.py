"""Smoke + timing for fine-tuning THROUGH Upsample Anything (backbone + head trained, kernels
fitted per frame), against AnyUp fine-tuned as the reference. Real round-1 fixed checkpoints,
real PASTIS train batches, the training step of exp.mistr.train (fwd + bwd + AdamW step).

Per arm: ms per training step, split into the kernel fit (UPA's 50-step per-frame optimization)
and the rest; the fit is what a kernel cache would remove. Also the one-time cost of fitting
the cache = fit ms per frame x frames in train + val + test.

    python -m exp.baselines.bench_upa_ft [--patches 16 12 8] [--steps 12]
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr.train import step  # noqa: E402
from manyup.mistr import load_legacy  # noqa: E402
from manyup.mistr.baselines import build_model, build_selector_for  # noqa: E402
from manyup.mistr.config import RunConfig, apply_overrides  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402

FIXED = {16: "fixed_pastis_S16Tsea_ep100_seed0_1c2a9a55", 12: "fixed_pastis_S12Tsea_ep100_seed0_859d6087",
         8: "fixed_pastis_S8Tsea_ep100_seed0_3adff4d3"}
ARMS = {"anyup_ft": "baseline.upsampler=anyup",
        "upa_feat_ft": "baseline.upsampler=upa",
        "upa_pred_ft": "baseline.upsampler=upa baseline.space=predictions"}


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", nargs="+", type=int, default=[16, 12, 8])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warm", type=int, default=2)
    a = ap.parse_args()
    task = TASKS["pastis"]
    n_batches = {s: len(gpu_loader(task, s, 8, 4, False)) for s in ("train", "val", "test")}
    print("batches of 8:", n_batches, flush=True)
    rows = []
    for P in a.patches:
        dl = gpu_loader(task, "train", 8, 8, True)
        for arm in a.arms:
            ov = (f"task=pastis model.attention=joint model.coarse_patch={P} train.init_from={FIXED[P]} "
                  f"train.batch_size=8 train.lr=3e-3 baseline.method=upsample {ARMS[arm]}").split()
            cfg = apply_overrides(RunConfig(), ov)
            torch.manual_seed(0)
            model = build_model(task, cfg).cuda()
            load_legacy(model, FIXED[P])
            if hasattr(model, "after_warm_start"):
                model.after_warm_start()
            model.train()
            sel = build_selector_for(task, cfg, model, None)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
            loss_fn = task.loss().cuda()
            fit_s, frames = [0.0], [0]
            up = model.upsampler
            if hasattr(up, "fit"):
                orig = up.fit

                def timed(guide, grid, _orig=orig):
                    t0 = sync_time()
                    r = _orig(guide, grid)
                    fit_s[0] += sync_time() - t0
                    frames[0] += len(guide)
                    return r
                up.fit = timed
            torch.cuda.reset_peak_memory_stats()
            total, n = 0.0, 0
            for i, batch in enumerate(dl):
                if i == a.warm:
                    fit_s[0], frames[0] = 0.0, 0
                if i >= a.warm + a.steps:
                    break
                t0 = sync_time()
                logits, aux, _ = step(model, sel, batch)
                loss = loss_fn(logits, batch.target.cuda())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                dt = sync_time() - t0
                if i >= a.warm:
                    total, n = total + dt, n + 1
            ms = 1000 * total / n
            fit_ms = 1000 * fit_s[0] / n
            per_frame = 1000 * fit_s[0] / max(frames[0], 1)
            ep_min = ms * n_batches["train"] / 60e3
            ep_cached = (ms - fit_ms) * n_batches["train"] / 60e3
            cache_min = per_frame * frames[0] / max(n, 1) * sum(n_batches.values()) / 60e3
            r = dict(P=P, arm=arm, ms_step=round(ms), fit_ms=round(fit_ms),
                     frames_per_step=round(frames[0] / n, 1), fit_ms_per_frame=round(per_frame, 1),
                     epoch_min_fit_in_loop=round(ep_min, 1), epoch_min_cached=round(ep_cached, 1),
                     h50_fit_in_loop=round(50 * ep_min / 60, 1), h50_cached=round(50 * ep_cached / 60, 1),
                     cache_fit_min=round(cache_min, 1),
                     peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                     loss=round(loss.item(), 3))
            print(r, flush=True)
            rows.append(r)
            del model, opt
            torch.cuda.empty_cache()
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
