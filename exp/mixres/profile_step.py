"""Where a MiSTR training run spends its time, on one GPU: the data loader alone, the GPU work alone
(batches already on the GPU), and the epoch's extras (val pass, state save).

    python -m exp.mixres.profile_step --config <run json> [--batches 30] [--workers 8]

Stage 1 (oracle crops, train.stage1_attn) and stage 2 (the configured selector and attn) are
timed separately; the model is untrained, so stage-2 crop counts come from q_s of an untrained
threshold (close to the trained ~q_s share).
"""
import argparse
import json
import time
from pathlib import Path

import torch

from exp.common.tasks import TASKS
from exp.mixres.train import evaluate, oracle_selector, set_attn, step
from manyup.mixres.baselines import build_model, build_selector_for
from manyup.mixres.config import RunConfig, apply_overrides, from_dict
from manyup.mixres.data import Batch, loader
from manyup.mixres.selectors import Context


def to_gpu(x):
    """A Batch (or part of it) with every tensor on the GPU, structure kept."""
    if torch.is_tensor(x):
        return x.cuda(non_blocking=True)
    if isinstance(x, Batch):
        return Batch(*(to_gpu(getattr(x, f)) for f in
                       ("ms", "ss", "season", "present", "target", "frac", "dates")))
    if isinstance(x, dict):
        return {k: to_gpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)) and not hasattr(x, "_fields"):
        return type(x)(to_gpu(v) for v in x)
    if hasattr(x, "_fields"):           # NamedTuple (MaskedOlmoEarthSample)
        return type(x)(*(to_gpu(v) for v in x))
    return x


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def time_loader(dl, n):
    it = iter(dl)
    next(it)                            # (worker start-up)
    t = time.perf_counter()
    for _ in range(n):
        next(it)
    return (time.perf_counter() - t) / n


def time_train(model, sel, batches, loss_fn, opt, warm=3):
    model.train()
    for m in sel.modules():
        m.train()
    ts, crops = [], 0
    for i, b in enumerate(batches):
        t = sync()
        logits, aux, nc = step(model, sel, b)
        loss = loss_fn(logits, b.target)
        if aux is not None:
            loss = loss + aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss.item()
        if i >= warm:
            ts.append(sync() - t)
            crops += nc
    n = len(ts)
    return sum(ts) / n, crops / n / batches[0].target.shape[0]


def time_eval(model, sel, batches, warm=2):
    model.eval()
    for m in sel.modules():
        m.eval()
    ts = []
    with torch.no_grad():
        for i, b in enumerate(batches):
            t = sync()
            step(model, sel, b)
            if i >= warm:
                ts.append(sync() - t)
    return sum(ts) / len(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--init", default="", help="a trained checkpoint (realistic stage-2 crops)")
    ap.add_argument("--skip_stage1", action="store_true")
    ap.add_argument("--gpu_data", action="store_true", help="manyup.mixres.gpu_data loaders")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = apply_overrides(from_dict(RunConfig, json.loads(Path(a.config).read_text())),
                          a.overrides)
    task = TASKS[cfg.task]
    torch.manual_seed(0)
    model = build_model(task, cfg).cuda()
    if a.init:
        ck = torch.load(f"checkpoints/{a.init}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]["model"] if "selector" in ck["model"] else ck["model"])
    bs = cfg.train.batch_size or task.batch_size[16]
    if a.gpu_data:
        from manyup.mixres.gpu_data import gpu_loader
        mk = lambda s, w, sh: gpu_loader(task, s, bs, w, sh)                   # noqa: E731
    else:
        mk = lambda s, w, sh: loader(task, s, bs, w, sh)                       # noqa: E731
    dl = mk("train", a.workers, True)
    n_train = len(dl)
    n_val = len(mk("val", 0, False))
    print(f"{cfg.name()}\n  batch {bs}, {n_train} train / {n_val} val batches per epoch")

    t_load = time_loader(dl, a.batches)
    print(f"  loader{' (gpu_data)' if a.gpu_data else ''}, {a.workers} workers: "
          f"{t_load * 1e3:.0f} ms/batch")
    dl0 = mk("train", 0, True)
    t0 = time.perf_counter()
    batches = [b for _, b in zip(range(a.batches), dl0)]
    t_load1 = (time.perf_counter() - t0) / a.batches
    print(f"  loader, 1 process: {t_load1 * 1e3:.0f} ms/batch "
          f"(= {t_load1 / bs * 1e3:.1f} ms of CPU per sample)")
    t = sync()
    gb = [to_gpu(b) for b in batches]
    print(f"  host -> GPU copy: {(sync() - t) / len(gb) * 1e3:.1f} ms/batch")

    example = (gb[0].ms, gb[0].ss)
    selector = build_selector_for(task, cfg, model, example)
    oracle = oracle_selector(cfg, model, example) if cfg.train.stage1_epochs else None
    loss_fn = task.loss().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    res = {}
    if oracle is not None and not a.skip_stage1:
        set_attn(model, cfg.train.stage1_attn)
        res["stage1"] = time_train(model, oracle, gb, loss_fn, opt)
    set_attn(model, cfg.model.attn)
    if a.init and "selector" in ck:
        selector_sd = ck["selector"]
        torch.nn.ModuleList(selector.modules()).load_state_dict(selector_sd)
    with torch.no_grad():      # the global threshold from a few batches (no trained EMA yet)
        st = getattr(selector, "state", None)
        if st is not None and not a.init:
            u = torch.cat([selector.threshold_values(Context.from_batch(model, b)).float()
                           for b in gb[:8]])
            st.tab_s.copy_(torch.quantile(u[:4_000_000], torch.linspace(0, 1, st.LEVELS,
                                                                       device=u.device)))
            st.seen.fill_(1)
    res["stage2"] = time_train(model, selector, gb, loss_fn, opt)
    t_ev = time_eval(model, selector, gb)
    S1, E = cfg.train.stage1_epochs, cfg.train.epochs
    for k, (t, c) in res.items():
        print(f"  GPU {k} train step: {t * 1e3:.0f} ms/batch, {c:.0f} crops/sample "
              f"-> {t * n_train / 60:.2f} min/epoch if never data-bound")
    print(f"  GPU eval step: {t_ev * 1e3:.0f} ms/batch -> val pass {t_ev * n_val / 60:.2f} min")
    sd = {"model": model.state_dict(), "opt": opt.state_dict()}
    t = time.perf_counter()
    torch.save(sd, "/tmp/_profile_state.pt")
    print(f"  state save: {time.perf_counter() - t:.1f} s")
    epoch = {k: max(t, t_load) * n_train for k, (t, _) in res.items()}
    if "stage1" not in epoch:
        epoch["stage1"] = epoch["stage2"]
    tot = ((epoch.get("stage1", 0) * S1 + epoch["stage2"] * (E - S1)
            + max(t_ev, t_load) * n_val * E) / 3600)
    print(f"  estimate ({S1} + {E - S1} epochs, train + val each epoch, loader-bound where "
          f"slower): {tot:.2f} h")


if __name__ == "__main__":
    main()
