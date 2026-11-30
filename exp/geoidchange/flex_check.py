"""attn=flex vs attn=chunk equivalence + speed (2026-11-22): same model / batch, forward outputs and grads."""
import sys, time, torch, numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
import exp.geoidchange.tiletrack as tt

kw = dict(a.split("=", 1) for a in sys.argv[1:])
lr_ps, crop, q, T, bs = int(kw.get("lr", 32)), int(kw.get("crop", 8)), float(kw.get("q", 0.2)), int(kw.get("T", 13)), int(kw.get("bs", 8))
tt.FAST_PREP = True
LT = tt.LongTrack
LT.mix_p, LT.near_days, LT.mix_ref, LT.mix_flood, LT.mix_frac, LT.k_min, LT.ref_n = 1.0, 0.0, False, True, (0.1, 0.4), 1, 0
LT.min_hist, LT.gap_days, LT.root = 30.0, 28.0, "data/GEOID-Flood-tileseries-long2/cache"
torch.manual_seed(0); np.random.seed(0)
tr = LT("train", T, augment=True, n=bs * 4)
dl = DataLoader(tr, batch_size=bs, shuffle=False, num_workers=4, collate_fn=tt.collate, drop_last=True)
batches = [b for b in dl]
net = tt.EventTrack(lr_ps, crop, "self", 3).cuda()
net.ref_n, net.budget_scope, net.causal, net.q_unit = 0, "batch", True, "series"
net.add_unet()
net.load_state_dict(torch.load(kw.get("init", "checkpoints/geoidchange/trkO_fix32_cont_ceu_s0.pt"), map_location="cuda"), strict=False)
tt.GRAD_CKPT = kw.get("ckpt", "1") == "1"


def step(b, mode, grad=True):
    tt.ATTN = mode
    s, d, v, post, y, _, _, last = b
    yt = tt.batch_targets(last, y, post, v, tr)
    net.zero_grad(set_to_none=True)
    net.train()
    torch.manual_seed(1)
    out, m, info = net(s, d, v, post, "joint", q, target=yt)
    loss = F.cross_entropy(m.flatten(0, 1).float(), yt.flatten(0, 1), ignore_index=-1) + \
        F.cross_entropy(out.flatten(0, 1).float(), yt.flatten(0, 1), ignore_index=-1)
    if "unet" in info and len(info["unet"][0]):
        ub, ut, ulg = info["unet"]
        loss = loss + F.cross_entropy(ulg, yt[ub, ut], ignore_index=-1)
    loss.backward()
    g = torch.cat([p.grad.flatten().float() for p in net.parameters() if p.grad is not None])
    return out.detach().float(), loss.item(), g, info["crops"]


for mode in ("chunk", "flex"):           # warm-up (compile)
    step(batches[0], mode)
o1, l1, g1, c1 = step(batches[1], "chunk")
o2, l2, g2, c2 = step(batches[1], "flex")
print(f"crops {c1} {c2} loss {l1:.5f} {l2:.5f} | out max|d| {(o1 - o2).abs().max():.4f} mean|d| {(o1 - o2).abs().mean():.5f}"
      f" | grad cos {F.cosine_similarity(g1, g2, 0):.5f} rel {(g1 - g2).norm() / g1.norm():.4f}", flush=True)
o3, l3, g3, _ = step(batches[1], "chunk")   # chunk vs itself: the bf16 noise floor
print(f"chunk-vs-chunk out max|d| {(o1 - o3).abs().max():.4f} grad cos {F.cosine_similarity(g1, g3, 0):.5f}", flush=True)
for mode in ("chunk", "flex"):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for b in batches[2:]:
        step(b, mode)
    torch.cuda.synchronize()
    print(f"{mode}: {(time.time() - t0) / len(batches[2:]):.2f} s/batch, mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G", flush=True)
