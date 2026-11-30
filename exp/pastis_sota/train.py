"""Continue a trained MiSTR with a new decoder (exp.pastis_sota.decoders), PASTIS SOTA add-on.

    python -u -m exp.pastis_sota.train --init <checkpoint name> --decoder conv|query|none \
        [--epochs 30] [--lr 1e-3] [--emb 64] [--seed 0] [--max_hours 2.5]

Warm start from checkpoints/<init>.pt (weights + selector state, its RunConfig). Schedule
as exp.mistr.train for a warm start: loaded weights at lr x 0.1, the new decoder at lr,
ReduceLROnPlateau on val mIoU; best-val epoch -> val-refit selector threshold -> test.
Resumable per epoch (checkpoints/pastis_sota/<name>_state.pt); results ->
results/pastis_sota/sota.csv. Only reads the main code (manyup.mistr, exp.mistr.train).
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.optim.lr_scheduler import ReduceLROnPlateau  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr import train as T  # noqa: E402
from exp.olmoearth.train import (SCHEDULER_COOLDOWN, SCHEDULER_FACTOR,  # noqa: E402
                                 SCHEDULER_PATIENCE, UNFREEZE_LR_FACTOR, _append, _brief)
from exp.pastis_sota.decoders import SotaMiSTR  # noqa: E402
from manyup.mistr.baselines import build_selector_for  # noqa: E402
from manyup.mistr.config import RunConfig, from_dict  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402
from manyup.mistr.selection import CoarsePass  # noqa: E402
from manyup.mistr.windows import set_tile  # noqa: E402

CK = Path("checkpoints/pastis_sota")
OUT = Path("results/pastis_sota/sota.csv")
SUB = 1


def step(model, selector, batch):
    """exp.mistr.train.step without its no-crop shortcut (that would skip the new decoder)."""
    ctx = CoarsePass.from_batch(model, batch)
    sel = selector(ctx)
    reuse = not model.training and not torch.is_grad_enabled()
    out = model(batch.ms, batch.ss, batch.season, batch.present, sel.plan, sel.logw,
                batch.dates, ctx.coarse_tokens if reuse else None,
                ctx.coarse_cache if reuse else None)
    return out.prediction, sel.aux, T.n_crops(sel.plan)


@torch.no_grad()
def evaluate(model, selector, task, dl, limit=0):
    model.eval()
    for m in selector.modules():
        m.eval()
    meter, crops, n = task.meter(), 0, 0
    for i, batch in enumerate(dl):
        if limit and i >= limit:
            break
        logits, _, nc = step(model, selector, batch)
        meter.update(logits, batch.target.cuda())
        crops, n = crops + nc, n + batch.target.shape[0] / SUB
    return meter.compute(), crops / max(n, 1)


@torch.no_grad()
def measure(model, selector, dl, batches=10**9):
    from exp.bench.flop_trace import count_macs
    model.eval()
    for m in selector.modules():
        m.eval()
    n = 0
    with count_macs() as count:
        for i, batch in enumerate(dl):
            if i >= batches:
                break
            step(model, selector, batch)
            n += batch.target.shape[0] / SUB
    return {"gmacs_test": round(count.total / n / 1e9, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--decoder", choices=["none", "conv", "query"], required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=0, help="64 px samples; 0: the init run's")
    ap.add_argument("--freeze", action="store_true",
                    help="train only the new decoder; every loaded weight stays as loaded")
    ap.add_argument("--max_hours", type=float, default=2.5)
    ap.add_argument("--limit", type=int, default=0, help="smoke: batches per split")
    a = ap.parse_args(argv)

    ck = torch.load(f"checkpoints/{a.init}.pt", map_location="cpu", weights_only=False)
    cfg = from_dict(RunConfig, ck["config"])
    task = TASKS[cfg.task]
    tag = {**vars(a), "max_hours": None, "limit": None}
    if not a.freeze:                    # (runs from before the flag keep their names)
        tag.pop("freeze")
    tag = json.dumps(tag, sort_keys=True)
    name = (f"sota_{a.decoder}{'_frozen' if a.freeze else ''}_e{a.emb}_ep{a.epochs}_bs{a.batch_size or cfg.train.batch_size}"
            f"_seed{a.seed}_"
            f"{hashlib.md5(tag.encode()).hexdigest()[:8]}" + ("_smoke" if a.limit else ""))
    CK.mkdir(parents=True, exist_ok=True)
    state_path = CK / f"{name}_state.pt"
    if state_path.exists() and torch.load(state_path, weights_only=False).get("done"):
        print(f"{state_path}: finished")
        return

    global SUB
    torch.manual_seed(a.seed)
    set_tile(cfg.model.tile_px)
    SUB = T.SUB = (64 // cfg.model.tile_px) ** 2
    model = SotaMiSTR(task, cfg.model, a.decoder, a.emb).cuda()
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    new = {n for n, _ in model.named_parameters() if n.startswith(("emb_linear.", "dec."))}
    if unexpected or set(missing) - new:
        raise KeyError(f"missing {sorted(set(missing) - new)[:5]} unexpected {unexpected[:5]}")
    bs = a.batch_size or cfg.train.batch_size
    dl = {s: T.SplitTiles(gpu_loader(task, s, bs, cfg.train.num_workers, s == "train"),
                          64 // cfg.model.tile_px) for s in ("train", "val", "test")}
    b0 = next(iter(dl["val"]))
    selector = build_selector_for(task, cfg, model, (b0.ms, b0.ss))
    nets = nn.ModuleList(selector.modules())
    nets.load_state_dict(ck["selector"])
    nets.cuda()
    print(f"run {name} from {a.init}\n  {vars(a)}\n  new params "
          f"{sum(p.numel() for p in model.new_parameters()) / 1e6:.2f}M", flush=True)

    ids = {id(p) for p in model.new_parameters()}
    if a.freeze:
        if not ids:
            raise ValueError("--freeze with --decoder none: nothing to train")
        for p in model.parameters():
            p.requires_grad_(id(p) in ids)
        groups = [{"params": model.new_parameters(), "lr": a.lr}]
    else:
        groups = [{"params": [p for p in model.parameters() if id(p) not in ids],
                   "lr": a.lr * UNFREEZE_LR_FACTOR}]
        if ids:
            groups.append({"params": model.new_parameters(), "lr": a.lr})
    opt = torch.optim.AdamW(groups)
    sched = ReduceLROnPlateau(opt, mode="max", factor=SCHEDULER_FACTOR,
                              patience=SCHEDULER_PATIENCE, cooldown=SCHEDULER_COOLDOWN)
    loss_fn = task.loss().cuda()

    def state():
        return {"model": model.state_dict(), "selector": nets.state_dict()}

    start, hours_before, epoch_s = 0, 0.0, None
    best, best_epoch, best_val, best_state = None, -1, None, None
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]["model"])
        nets.load_state_dict(st["model"]["selector"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, hours_before, epoch_s = st["epoch"], st["hours"], st["epoch_s"]
        best, best_epoch, best_val, best_state = (st["best"], st["best_epoch"], st["best_val"],
                                                  st["best_state"])
        print(f"resumed after epoch {start}")
    elif a.limit:               # smoke: the loaded model on a few val batches
        print(f"epoch 0 (loaded, {a.limit} batches) val "
              f"{_brief(evaluate(model, selector, task, dl['val'], a.limit)[0])}", flush=True)
    else:                       # epoch 0 = the loaded model (every arm starts there exactly)
        v0, _ = evaluate(model, selector, task, dl["val"])
        print(f"epoch 0 (loaded) val {_brief(v0)}", flush=True)
        best, best_epoch, best_val = v0["primary"], 0, v0
        best_state = {k: {p: t.detach().cpu().clone() for p, t in v.items()}
                      for k, v in state().items()}
    t_start = time.time()

    for epoch in range(start, a.epochs):
        if epoch_s and (time.time() - t_start + 1.1 * epoch_s) / 3600 > a.max_hours:
            print(f"STOPPED before epoch {epoch + 1} (max_hours); rerun to resume")
            return
        e0 = time.time()
        torch.manual_seed(a.seed + epoch)
        if a.freeze:        # loaded modules in eval mode (no drop-path): fixed features
            model.eval()
            model.emb_linear.train()
            model.dec.train()
        else:
            model.train()
        nets.train()
        loss_sum, n = 0.0, 0
        for i, batch in enumerate(dl["train"]):
            if a.limit and i >= a.limit:
                break
            logits, aux, _ = step(model, selector, batch)
            loss = loss_fn(logits, batch.target.cuda())
            if aux is not None:
                loss = loss + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum, n = loss_sum + loss.item(), n + 1
            if i % 200 == 0:
                print(f"  step {i}/{len(dl['train'])} loss {loss.item():.4f}", flush=True)
        val, _ = evaluate(model, selector, task, dl["val"], a.limit)
        sched.step(val["primary"])
        print(f"epoch {epoch + 1}/{a.epochs} ({(time.time() - e0) / 60:.1f} min, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) train_loss "
              f"{loss_sum / max(n, 1):.4f} | val {_brief(val)}", flush=True)
        if best is None or val["primary"] > best:
            best, best_epoch, best_val = val["primary"], epoch + 1, val
            best_state = {k: {p: t.detach().cpu().clone() for p, t in v.items()}
                          for k, v in state().items()}
        epoch_s = time.time() - e0
        tmp = state_path.with_suffix(".tmp")
        torch.save({"model": state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "hours": hours_before + (time.time() - t_start) / 3600,
                    "epoch_s": epoch_s, "best": best, "best_epoch": best_epoch,
                    "best_val": best_val, "best_state": best_state}, tmp)
        tmp.replace(state_path)

    model.load_state_dict(best_state["model"])
    nets.load_state_dict(best_state["selector"])
    T.val_threshold(model, selector, dl["val"], a.limit)
    test, crops = evaluate(model, selector, task, dl["test"], a.limit)
    cost = measure(model, selector, dl["test"], a.limit or 10**9)
    hours = hours_before + (time.time() - t_start) / 3600
    print(f"TEST {name} (best val epoch {best_epoch}, val {best:.4f}): {_brief(test)} | "
          f"{crops:.0f} crops/sample | {cost['gmacs_test']:.1f} GMACs/sample", flush=True)
    if a.limit:
        return
    torch.save({"args": vars(a), "config": cfg.to_dict(), "model": best_state["model"],
                "selector": {k: v.detach().cpu() for k, v in nets.state_dict().items()}},
               CK / f"{name}.pt")
    _append(OUT, {"job": os.environ.get("SLURM_JOB_ID", ""), "run": name, "init": a.init,
                  **{k: v for k, v in vars(a).items() if k not in ("init", "limit")},
                  "best_epoch": best_epoch, "hours": round(hours, 2),
                  "test_crops_per_sample": round(crops, 1), **cost,
                  **{f"val_{k}": round(v, 5) for k, v in best_val.items()},
                  **{f"test_{k}": round(v, 5) for k, v in test.items()}})
    torch.save({"done": True}, state_path)


if __name__ == "__main__":
    main()
