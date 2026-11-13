"""What did the oracle warm-up change? Compare trained MiSTR models that differ only in their
warm-up (oracle / none / random; exp stage-1 ablation, 2026-11-12) on one split, batch by batch.

    python -m exp.mistr.diagnose_warmup --ckpts oracle=<ckpt> none=<ckpt> random=<ckpt> \
        [--split val] [--limit 0] [--out results/diagnostics/warmup_<tag>.json]

(<ckpt>: a checkpoints/<name>.pt stem; every model must share task and resolution pair.)
Classification tasks only. Reported, per model m (and per pair of models):

  swap        mIoU of model m with the windows model n's selector picks (m's own coarse pass
              re-used): weights vs selection. Also m with no windows (its coarse pass) and, at m's
              own number of windows per sample (matched_plans): the windows of highest own
              coarse label loss / random windows (attention's step), m's windows with the step
              whose own map has the lowest label loss, and both oracles.
  where       the picked windows (any step): how many, overlap with the other models' picks,
              precision against a shared referee (the top-q windows by the MEAN coarse label
              loss of all the models), their mean referee / own coarse loss relative to all windows
  when        on the picked windows: the picked step = the step whose own coarse map has the
              lowest label loss (own model; referee: summed over the models); agreement of two
              models' steps on the windows both picked
  pixels      pixel accuracy inside each set of picked windows: m's coarse pass vs m with those
              windows (the fine pass's gain there); m's coarse accuracy outside its own picks
  attention   at pixels inside m's own windows, the decoder's softmax weight on the fine tokens /
              on the coarse token of the step they re-encode ("overlapping") / on the other
              coarse steps; the fine share when that step is the oracle's vs not; per-candidate
              cross-entropy of the fine tokens' own maps vs the overlapping coarse token's
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange

from exp.common.tasks import IGNORE, TASKS
from exp.mistr.train import set_attn
from manyup.mistr.baselines import build_model, build_selector_for
from manyup.mistr.config import load
from manyup.mistr.selection import (CoarsePass, WindowSelector, pixel_label_loss,
                                    season_maps)
from manyup.mistr.windows import LOOKUP_PS, TILE, Windows


def load_run(stem: str):
    ck = torch.load(f"checkpoints/{stem}.pt", map_location="cpu", weights_only=False)
    cfg = load(ck["config"])
    task = TASKS[cfg.task]
    model = build_model(task, cfg, ).cuda()
    model.load_state_dict(ck["model"])
    set_attn(model, cfg.model.attention)
    model.eval()
    return cfg, task, model, ck["selector"]


def make_selector(task, cfg, model, example, state, **select):
    """The run's window selector (its saved, val-refit threshold), select.* overridden."""
    c = replace(cfg, select=replace(cfg.select, **select)) if select else cfg
    sel = build_selector_for(task, c, model, example)
    if not isinstance(sel, WindowSelector):
        raise ValueError(f"{cfg.name()}: not a MiSTR run")
    sel.state.load_state_dict({k[2:]: v for k, v in state.items()
                               if k.startswith("0.") and k[2:] in sel.state.state_dict()})
    sel.state.eval()
    return sel


def dense(plan, B, NS, season, G, wp):
    """Windows -> (B, NS, G, G) bool: (sample, coarse step, window) re-encoded."""
    d = torch.zeros(B, NS, G, G, dtype=torch.bool, device=season.device)
    if len(plan):
        d[plan.b, season[plan.b, plan.t], plan.py // wp, plan.px // wp] = True
    return d


def to_px(m, wp):
    """(B, G, G) -> (B, 64, 64)."""
    return m.repeat_interleave(wp, -2).repeat_interleave(wp, -1)


def to_cells(m):
    """(B, 64, 64, ...) pixel map -> (B, Q, 16, ...), the decoder's cell layout."""
    c = LOOKUP_PS
    return rearrange(m, "b (y i) (x j) ... -> b (y x) (i j) ...", i=c, j=c)


@torch.no_grad()
def step_loss(model, ctx, wp):
    """(B, NS, G, G) each coarse step's own map's mean label loss per window (+inf: unused step,
    or no labelled pixel)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m = season_maps(model, ctx.out0.coarse_features)
    t = ctx.target.repeat_interleave(ctx.NS, 0)
    px = pixel_label_loss(m.float(), t)
    lab = (t >= 0).float()
    s = F.avg_pool2d(px[:, None], wp)[:, 0] / F.avg_pool2d(lab[:, None], wp)[:, 0].clamp(min=1e-6)
    s = s.view(ctx.B, ctx.NS, *s.shape[-2:])
    return s.masked_fill(~ctx.used[:, :, None, None], float("inf"))


@torch.no_grad()
def mixed_parts(model, ctx, plan):
    """The mixed pass of model on plan with the decoder's parts: -> (prediction, weights
    (B, Q, K, 16), candidate logits (B, Q, K, C, 16), crop index per crop slot (B, Q, M))."""
    ms, ss, season, present = model._inputs(ctx.ms, ctx.ss, ctx.season, ctx.present)
    plans, _ = model.split(plan)
    if len(plans) != 1 or model.cfg.fine_patch:
        raise ValueError("one window group, no fine_patch split")
    p = plans[0]
    lr = ctx.coarse_tokens
    crops = [(model.tokenize_crops(ms, p, season, lr), p)]
    lr_F, hr_F = model.encode(lr, crops, ss.timestamps.shape[1], ctx.coarse_cache)
    img, (wgt, cand, _, cid) = model.readout(
        model.head.linear, lr_F, season, present, hr_F, (p.b, p.t, p.y, p.x), None,
        torch.ones_like(p.b), hr_px=(p.py + model.lo, p.px + model.lo), hr_fp=p.patch,
        parts=True)
    return img, wgt, cand, cid


def matched_plans(sel, ctx, win, step, wloss, okw, sloss, wp):
    """Plans with the same number of windows per sample as the model's own picks (win
    (B, G, G), their steps step (B, G, G)):
      where_oracle   the windows with the highest own coarse label loss, attention's step
      where_random   random windows, attention's step
      when_oracle    the own windows, the step whose own map has the lowest label loss
      both_oracle    where_oracle's windows, when_oracle's step rule
    -> {name: Windows}."""
    B, G = win.shape[0], win.shape[-1]
    n = win.flatten(1).sum(1)                                                  # (B,)
    r, _ = sel.attention_ranking(ctx)
    att = sel._up(r.shape[-1], r.device)(r).argmax(1)                          # (B, G, G)
    best = sloss.argmin(1)

    def top_n(score):
        order = score.flatten(1).argsort(1, descending=True).argsort(1)        # rank per window
        return (order < n[:, None]).view(B, G, G)

    lo = top_n(wloss.masked_fill(~okw, float("-inf")))
    rnd = top_n(torch.rand(B, G, G, device=win.device))

    def plan(w, st):
        valid = ctx.valid
        hr = (w[:, None] & (ctx.season[:, :, None, None] == st[:, None])
              & valid[:, :, None, None])                                       # (B, T, G, G)
        return Windows.from_grid(hr, wp)

    return {"where_oracle": plan(lo, att), "where_random": plan(rnd, att),
            "when_oracle": plan(win, best), "both_oracle": plan(lo, best)}


class Acc:
    """Named running sums."""

    def __init__(self):
        self.s = {}

    def add(self, k, v, n=1.0):
        a = self.s.setdefault(k, [0.0, 0.0])
        a[0] += float(v)
        a[1] += float(n)

    def mean(self):
        return {k: (v / n if n else float("nan")) for k, (v, n) in self.s.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="label=checkpoint stem")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0, help="batches (0: the whole split)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    labels, runs = [], {}
    for s in a.ckpts:
        k, stem = s.split("=", 1)
        labels.append(k)
        runs[k] = load_run(stem) + (stem,)
    cfg0, task = runs[labels[0]][0], runs[labels[0]][1]
    if task.kind != "classification":
        raise ValueError("classification tasks only")
    for k in labels:
        c = runs[k][0]
        if (c.task, c.model.coarse_patch, c.model.window_px, c.select) != \
                (cfg0.task, cfg0.model.coarse_patch, cfg0.model.window_px, cfg0.select):
            raise ValueError(f"{k}: another task / pair / selection than {labels[0]}")
    wp = cfg0.model.window_px
    if TILE % wp or runs[labels[0]][2].lo:
        raise ValueError("windows must tile the 64 px tile")
    G, q = TILE // wp, cfg0.select.percentage
    from manyup.mistr.data import gpu_loader
    bs = cfg0.train.batch_size or task.batch_size[16]
    dl = gpu_loader(task, a.split, bs, 8, False)

    sels = {}
    acc = Acc()
    meters = {}

    def meter(key):
        if key not in meters:
            meters[key] = task.meter()
        return meters[key]

    for i, batch in enumerate(dl):
        if a.limit and i >= a.limit:
            break
        if not sels:
            ex = (batch.ms, batch.ss)
            for k in labels:
                cfg, _, model, st, _ = runs[k]
                sels[k] = make_selector(task, cfg, model, ex, st)
        target = batch.target.cuda()
        lab = target != IGNORE                                                   # (B, 64, 64)
        ctx, plan, pick, coarse, closs, sloss = {}, {}, {}, {}, {}, {}
        for k in labels:
            model = runs[k][2]
            ctx[k] = CoarsePass.from_batch(model, batch)
            plan[k] = sels[k](ctx[k]).plan
            B, NS = ctx[k].B, ctx[k].NS
            pick[k] = dense(plan[k], B, NS, ctx[k].season, G, wp)                # (B, NS, G, G)
            coarse[k] = ctx[k].out0.prediction.float()
            closs[k] = pixel_label_loss(coarse[k], target)                     # (B, 64, 64)
            sloss[k] = step_loss(model, ctx[k], wp)                            # (B, NS, G, G)
            meter((k, "coarse")).update(coarse[k], target)
        B, NS = ctx[labels[0]].B, ctx[labels[0]].NS
        labw = F.avg_pool2d(lab[:, None].float(), wp)[:, 0]                    # labelled share
        okw = labw > 0                                                         # (B, G, G)
        pool = lambda m: F.avg_pool2d(m[:, None], wp)[:, 0] / labw.clamp(min=1e-6)  # noqa: E731
        ref_w = sum(pool(closs[k]) for k in labels) / len(labels)              # (B, G, G)
        ref_w = ref_w.masked_fill(~okw, float("-inf"))
        kq = max(1, round(q * G * G))
        top = torch.zeros_like(okw).flatten(1)
        top.scatter_(1, ref_w.flatten(1).topk(kq, 1).indices, True)
        top = top.view_as(okw) & okw
        ref_step = sum(sloss[k] for k in labels)                               # (B, NS, G, G)

        for k in labels:
            model, win = runs[k][2], pick[k].any(1)                            # (B, G, G)
            n_win = float(win.sum())
            acc.add(f"{k}/where/windows_per_sample", n_win, B)
            acc.add(f"{k}/where/fine_tokens_per_sample", len(plan[k]), B)
            acc.add(f"{k}/where/precision_vs_referee_topq", float((win & top).sum()), n_win)
            rw = ref_w.masked_fill(~okw, 0)
            acc.add(f"{k}/where/referee_loss_picked", float(rw[win & okw].sum()),
                    float((win & okw).sum()))
            acc.add(f"{k}/where/referee_loss_all", float(rw[okw].sum()), float(okw.sum()))
            ow = pool(closs[k]).masked_fill(~okw, 0)
            acc.add(f"{k}/where/own_loss_picked", float(ow[win & okw].sum()),
                    float((win & okw).sum()))
            acc.add(f"{k}/where/own_loss_all", float(ow[okw].sum()), float(okw.sum()))
            # when: the picked step vs the step with the lowest own / referee label loss
            step = pick[k].float().argmax(1)                                   # (B, G, G)
            sel_ok = win & okw
            for name, sl in (("own", sloss[k]), ("referee", ref_step)):
                best = sl.argmin(1)
                acc.add(f"{k}/when/picked_is_best_step_{name}",
                        float((step == best)[sel_ok].sum()), float(sel_ok.sum()))
            n_used = ctx[k].used.float().sum(1)[:, None, None].expand_as(win)
            acc.add(f"{k}/when/chance", float((1 / n_used)[sel_ok].sum()), float(sel_ok.sum()))
            # pixels outside own picks: the coarse pass alone
            out_px = ~to_px(win, wp) & lab
            corr = coarse[k].argmax(1) == target
            acc.add(f"{k}/pixels/coarse_acc_outside_own", float((corr & out_px).sum()),
                    float(out_px.sum()))
            acc.add(f"{k}/pixels/coarse_acc_all", float((corr & lab).sum()), float(lab.sum()))
            for n in labels:                       # overlap with the others' picks
                if n == k:
                    continue
                wn = pick[n].any(1)
                acc.add(f"{k}/where/jaccard_{n}", float((win & wn).sum()),
                        float((win | wn).sum()))
                both = win & wn & okw
                stn = pick[n].float().argmax(1)
                acc.add(f"{k}/when/same_step_as_{n}_on_shared", float((step == stn)[both].sum()),
                        float(both.sum()))

            # swap: model k with every model's windows (its own coarse pass re-used)
            for n in labels:
                if len(plan[n]):
                    pred = model(batch.ms, batch.ss, batch.season, batch.present, plan[n],
                                 seasons=ctx[k].coarse_tokens,
                                 lr_enc=ctx[k].coarse_cache).prediction.float()
                else:
                    pred = coarse[k]
                meter((k, f"windows_{n}")).update(pred, target)
                inside = to_px(pick[n].any(1), wp) & lab
                acc.add(f"{k}/pixels/acc_in_{n}_windows_mixed",
                        float(((pred.argmax(1) == target) & inside).sum()), float(inside.sum()))
                acc.add(f"{k}/pixels/acc_in_{n}_windows_coarse", float((corr & inside).sum()),
                        float(inside.sum()))
            # budget-matched variants: as many windows per sample as m's own picks
            for name, p in matched_plans(sels[k], ctx[k], win, step, pool(closs[k]), okw,
                                         sloss[k], wp).items():
                pred = (model(batch.ms, batch.ss, batch.season, batch.present, p,
                              seasons=ctx[k].coarse_tokens, lr_enc=ctx[k].coarse_cache)
                        .prediction.float() if len(p) else coarse[k])
                meter((k, name)).update(pred, target)
                acc.add(f"{k}/where/fine_tokens_per_sample_{name}", len(p), B)

            # attention at pixels inside own windows
            if not len(plan[k]):
                continue
            img, wgt, cand, cid = mixed_parts(model, ctx[k], plan[k])
            if i == 0:          # the parts path = the model's forward
                ref = model(batch.ms, batch.ss, batch.season, batch.present, plan[k],
                            seasons=ctx[k].coarse_tokens, lr_enc=ctx[k].coarse_cache).prediction
                print(f"{k}: parts vs forward max diff "
                      f"{(img.float() - ref.float()).abs().max().item():.2e}", flush=True)
            pt = plan[k].t
            Q = wgt.shape[1]
            fine_w = wgt[:, :, NS:].sum(2)                                     # (B, Q, 16)
            has = cid[..., 0] >= 0                                             # (B, Q)
            c0 = cid[..., 0].clamp(min=0)
            bq = torch.arange(B, device=cid.device)[:, None].expand(B, Q)
            s_cell = ctx[k].season[bq, pt[c0]].clamp(min=0)                     # (B, Q)
            over_w = wgt[:, :, :NS].gather(2, s_cell[:, :, None, None].expand(B, Q, 1, 16))[:, :, 0]
            seas_w = wgt[:, :, :NS].sum(2)
            tg = to_cells(target)                                              # (B, Q, 16)
            m_px = to_cells(to_px(win, wp)) & (tg != IGNORE) & has[..., None]
            n_px = float(m_px.sum())
            acc.add(f"{k}/attention/fine_share", float(fine_w[m_px].sum()), n_px)
            acc.add(f"{k}/attention/overlapping_coarse_share", float(over_w[m_px].sum()), n_px)
            acc.add(f"{k}/attention/other_coarse_share", float((seas_w - over_w)[m_px].sum()), n_px)
            # the step re-encoded is the oracle's (own season maps) or not
            gy = (torch.arange(Q, device=cid.device) // (TILE // LOOKUP_PS)) * LOOKUP_PS // wp
            gx = (torch.arange(Q, device=cid.device) % (TILE // LOOKUP_PS)) * LOOKUP_PS // wp
            best = sloss[k].argmin(1)                                          # (B, G, G)
            right = (best[:, gy, gx] == s_cell)[..., None].expand_as(m_px)
            for name, msk in (("best_step", m_px & right), ("other_step", m_px & ~right)):
                acc.add(f"{k}/attention/fine_share_when_{name}", float(fine_w[msk].sum()),
                        float(msk.sum()))
            # per-candidate correctness: cross-entropy of each candidate's own map
            lp = cand.float().log_softmax(3)                                   # (B, Q, K, C, 16)
            t_ = tg.clamp(min=0)[:, :, None, None, :].expand(-1, -1, lp.shape[2], 1, -1)
            ce = -lp.gather(3, t_)[:, :, :, 0]                                  # (B, Q, K, 16)
            fine_ok = (cid >= 0)[..., None].expand(-1, -1, -1, 16)
            ce_f = (ce[:, :, NS:] * fine_ok).sum(2) / fine_ok.sum(2).clamp(min=1)
            ce_o = ce[:, :, :NS].gather(2, s_cell[:, :, None, None].expand(B, Q, 1, 16))[:, :, 0]
            ce_out = F.cross_entropy(img.float(), target, ignore_index=IGNORE, reduction="none")
            acc.add(f"{k}/attention/ce_fine_tokens", float(ce_f[m_px].sum()), n_px)
            acc.add(f"{k}/attention/ce_overlapping_coarse", float(ce_o[m_px].sum()), n_px)
            acc.add(f"{k}/attention/ce_output", float(to_cells(ce_out)[m_px].sum()), n_px)
            acc.add(f"{k}/attention/fine_better_than_overlapping",
                    float((ce_f < ce_o)[m_px].sum()), n_px)
        if i % 10 == 0:
            print(f"batch {i}", flush=True)

    res = {"runs": {k: runs[k][4] for k in labels}, "split": a.split,
           "miou": {f"{k}/{v}": round(float(m.compute()["primary"]), 4)
                    for (k, v), m in sorted(meters.items())},
           "stats": {k: round(v, 4) for k, v in sorted(acc.mean().items())}}
    print(json.dumps(res, indent=1, default=lambda o: o.tolist()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.tolist()))


if __name__ == "__main__":
    main()
