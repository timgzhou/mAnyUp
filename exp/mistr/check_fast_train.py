"""manyup.mistr.FAST on vs off in TRAINING (2026-11-16), one process (bf16 differs across
processes): same init, same batches, stage 1 (oracle, joint) + stage 2 (selector, one-way) steps;
FAST off twice (the run-to-run floor) and on -> per-step losses, crop counts, final weights.

    python -m exp.mistr.check_fast_train <config.json> [...]
"""
import sys
import torch
import manyup.mistr as pkg
from manyup.mistr import encoder as enc
from manyup.mistr.config import load
from manyup.mistr.baselines import build_model, build_selector_for
from manyup.mistr.data import gpu_loader
from exp.common.tasks import TASKS
from exp.mistr.train import step, set_attn, warmup_selector

K = 6
for path in sys.argv[1:]:
    cfg = load(path)
    task = TASKS[cfg.task]
    bs = cfg.train.batch_size or task.batch_size[16]
    torch.manual_seed(0)
    it = iter(gpu_loader(task, "train", bs, 8, True))
    batches = [next(it) for _ in range(2 * K)]
    loss_fn = task.loss().cuda()
    res = {}
    for mode in ("off", "off2", "on"):
        fast = mode == "on"
        pkg.FAST = fast
        enc._TABLES.clear()
        torch.manual_seed(cfg.train.seed)
        model = build_model(task, cfg).cuda()
        selector = build_selector_for(task, cfg, model, (batches[0].ms, batches[0].ss))
        oracle = warmup_selector(cfg, model)
        opt = torch.optim.AdamW(list(model.parameters()) + [p for m in selector.modules()
                                                             for p in m.parameters()], lr=1e-4)
        losses = []
        torch.manual_seed(123)
        for i, b in enumerate(batches):
            s1 = i < K
            set_attn(model, cfg.train.warmup_attention if s1 else cfg.model.attention)
            model.train()
            logits, aux, nc = step(model, oracle if s1 else selector, b)
            loss = loss_fn(logits, b.target.cuda())
            if aux is not None:
                loss = loss + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append((loss.item(), nc))
        res[mode] = (losses, {k: v.detach().float().clone() for k, v in model.state_dict().items()})
        del model, opt
    print(cfg.name())
    (la, wa) = res["off"]
    for other in ("off2", "on"):
        lb, wb = res[other]
        dw = max((wa[k] - wb[k]).abs().max().item() for k in wa)
        dl = max(abs(x - y) for (x, _), (y, _) in zip(la, lb))
        dc = max(abs(n1 - n2) for (_, n1), (_, n2) in zip(la, lb))
        same = sum(x == y for (x, _), (y, _) in zip(la, lb))
        print(f"   off vs {other}: identical losses {same}/{len(la)}, max |loss diff| {dl:.2e}, "
              f"max crop-count diff {dc}, max |weight diff| {dw:.2e}", flush=True)
