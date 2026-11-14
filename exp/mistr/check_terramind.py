"""Checks of the TerraMind backbone (manyup.encoders.terramind) and OneWayEncoder's per-step
attention, on a PASTIS val batch:

  ref       our blocks on TerraMind-tiny's weights vs a plain re-implementation of TerraMind's
            encoder read straight from the checkpoint (224 px, ps16: positions = its grid)
  olmo      OlmoEarth through the edited OneWayEncoder vs the committed one (git HEAD), same
            weights, one process: bit-exact (embed, lr_trace, tail_multi joint + one-way)
  steps     per_step: perturbing season 2 (its composite and its months' crops) leaves every
            other step's outputs EXACTLY unchanged; season t's outputs = the model run on
            season t alone; tail_multi with / without lr_enc and lr_trace agree
  timing    one-way forward + backward ms, per step vs joint

    python -m exp.mistr.check_terramind
"""
from exp.common import olmo_bootstrap  # noqa: F401
import importlib.util  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample  # noqa: E402

from manyup.encoders.olmoearth import crop_patches  # noqa: E402
from manyup.encoders.terramind import MODS, ROOT, TerraMindOE, sincos_2d  # noqa: E402
from manyup.mistr import cache  # noqa: E402
from manyup.mistr.encoder import OneWayEncoder  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def ref_check():
    """TerraMind's encoder from the checkpoint, plainly (terramind_vit.TerraMindViT.forward with
    S2L2A + S1GRD, merge_method None) vs TerraMindOE's tokenizer + blocks."""
    sd = torch.load(ROOT / "TerraMind-1.0-tiny" / "TerraMind_v1_tiny.pt", map_location="cpu",
                    weights_only=True)
    tm = TerraMindOE("terramind_tiny").cuda().eval()
    g = torch.Generator().manual_seed(0)
    B, H, D = 2, 224, 192
    xs = {"untok_sen2l2a@224": torch.randn(B, 12, H, H, generator=g).cuda(),
          "untok_sen1grd@224": torch.randn(B, 2, H, H, generator=g).cuda()}
    toks = []
    for name, x in xs.items():
        e = f"encoder_embeddings.{name}."
        patches = x.view(B, x.shape[1], 14, 16, 14, 16).permute(0, 2, 4, 3, 5, 1).reshape(B, 196, -1)
        toks.append(patches @ sd[e + "proj.weight"].cuda().T + sd[e + "pos_emb"].cuda()
                    + sd[e + "mod_emb"].cuda())
    x = torch.cat(toks, 1)
    for i in range(12):
        p = lambda n: sd[f"encoder.{i}.{n}"].cuda()                               # noqa: E731
        h = F.layer_norm(x, (D,), p("norm1.weight"), p("norm1.bias"), 1e-6)
        qkv = (h @ p("attn.qkv.weight").T + p("attn.qkv.bias")).view(B, -1, 3, 3, 64).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, -1, D)
        x = x + a @ p("attn.proj.weight").T + p("attn.proj.bias")
        h = F.layer_norm(x, (D,), p("norm2.weight"), p("norm2.bias"), 1e-6)
        h = F.gelu(h @ p("mlp.fc1.weight").T + p("mlp.fc1.bias"))
        x = x + h @ p("mlp.fc2.weight").T + p("mlp.fc2.bias")
    ref = F.layer_norm(x, (D,), sd["encoder_norm.weight"].cuda(), sd["encoder_norm.bias"].cuda(), 1e-6)
    # ours: the same normalized pixels (all 12 / 2 bands: the B01 / B09 drop bypassed here)
    with torch.no_grad():
        mine = []
        for (m, (tmn, order, _, _, _)), x in zip(MODS.items(), xs.values()):
            e = f"encoder_embeddings.{tmn}."
            w = sd[e + "proj.weight"].cuda().view(D, 256, len(order)).permute(0, 2, 1)
            px = x.view(B, x.shape[1], 14, 16, 14, 16).permute(0, 2, 4, 1, 3, 5).reshape(B, 14, 14, -1, 256)
            t = torch.einsum("bhwcq,dcq->bhwd", px, w)
            gy, gx = torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij")
            c = lambda i: (i.float() * 16 + 8) / 16 - 0.5                          # noqa: E731
            pos = sincos_2d(c(gy).cuda(), c(gx).cuda(), D).view(14, 14, D)
            mine.append((t + pos + tm.mod_emb[m]).reshape(B, 196, D))
        y = torch.cat(mine, 1)
        seqlens = torch.full((B,), y.shape[1], device="cuda")
        mix = OneWayEncoder(tm, 0, "center", 16, attn="joint")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = tm.norm(mix.blocks(y.reshape(-1, D), seqlens, 0, 12)).float().view(B, -1, D)
    cos = F.cosine_similarity(out, ref, -1)
    print(f"ref: TerraMind-tiny encoder vs ours (bf16 FlashAttention): cosine min {cos.min():.6f} "
          f"mean {cos.mean():.6f}, max abs err {(out - ref).abs().max():.3f} (|ref| ~{ref.abs().mean():.2f})")
    return cos.min().item() > 0.999


def batch(n=4):
    it = iter(cache.CachedLoader("pastis", "val", n, False))
    return next(it)


def crops_of(b, n=12, p=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    B = b.season.shape[0]
    bb = torch.randint(0, B, (n,), generator=g).cuda()
    tt = torch.randint(0, 12, (n,), generator=g).cuda()
    yy = torch.randint(0, 64 - p + 1, (n,), generator=g).cuda()
    xx = torch.randint(0, 64 - p + 1, (n,), generator=g).cuda()
    return bb, tt, yy, xx, p


def run_mix(mix, b, crops, lr_enc_first=False):
    bb, tt, yy, xx, p = crops
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lr = mix.embed(b.ss, 16)
        hr = mix.embed(crop_patches(b.ms, bb, tt, yy, xx, p, pixels=True), p,
                       slot=b.season[bb, tt], py=yy, px=xx)
        enc = mix.lr_trace(lr) if lr_enc_first else None
        lx, (hx,) = mix.tail_multi(lr, [(hr, bb)], enc)
        l0, _ = mix.tail_multi(lr, [])
    return lr, hr, lx.float(), hx.float(), l0.float()


def olmo_check(b):
    """The edited OneWayEncoder (per_step off) vs git HEAD's on OlmoEarth-tiny."""
    from exp.common.config import MODEL_SIZE_TO_ID
    from manyup.encoders.olmoearth import OlmoEarthEncoder, OlmoEarthInput
    from exp.common.tasks import TASKS
    src = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:manyup/mistr/encoder.py"],
                         capture_output=True, text=True, check=True).stdout
    path = Path("/tmp") / f"old_encoder_{id(src)}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("old_encoder", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules["old_encoder"] = old            # (dataclasses look their module up)
    spec.loader.exec_module(old)
    task = TASKS["pastis"]
    enc = OlmoEarthEncoder(MODEL_SIZE_TO_ID["tiny"], OlmoEarthInput(task.olmoearth.modalities,
                           task.olmoearth.impute), 16, 64, name="tiny").encoder.cuda().eval()
    ok = True
    crops = crops_of(b)
    for attn in ("joint", "cross_hr"):
        outs = []
        for M in (old.OneWayEncoder, OneWayEncoder):
            mix = M(enc, 0, "center", 16, attn=attn).cuda().eval()
            with torch.no_grad():
                outs.append(run_mix(mix, b, crops, lr_enc_first=attn != "joint"))
        for name, i in (("lr tokens", 0), ("hr tokens", 1), ("lr out", 2), ("hr out", 3), ("lr alone", 4)):
            x, y = outs[0][i], outs[1][i]
            x, y = (x.x, y.x) if i < 2 else (x, y)
            same = torch.equal(x, y)
            ok &= same
            print(f"olmo {attn:8s} {name:10s} {'EQUAL' if same else 'DIFFER ' + str((x - y).abs().max().item())}")
    path.unlink()
    return ok


def perturb_season(b, s, months):
    """b with season s's composite and the months of that season replaced by noise."""
    def noisy(sample, idx):
        d = sample.as_dict()
        for k, v in list(d.items()):
            if k in MODS:
                v = v.clone()
                v[:, :, :, idx] = torch.randn_like(v[:, :, :, idx].float()).to(v.dtype)
                d[k] = v
        return MaskedOlmoEarthSample(**d)
    return type(b)(noisy(b.ms, months), noisy(b.ss, [s]), b.season, b.present, b.target, b.frac)


def steps_check(b):
    ok = True
    tm = TerraMindOE("terramind_tiny").cuda().eval()
    with torch.no_grad():                         # a nonzero time code, so it is exercised
        tm.time_proj.weight.normal_(0, 0.5)
    crops = crops_of(b, 40)
    bb, tt = crops[0], crops[1]
    for attn in ("joint", "cross_hr"):
        mix = OneWayEncoder(tm, 0, "center", 16, attn=attn).cuda().eval()
        assert mix.per_step
        with torch.no_grad():
            lr, hr, lx, hx, l0 = run_mix(mix, b, crops)
            _, _, lx2, hx2, l02 = run_mix(mix, b, crops, lr_enc_first=True)
            s = 2
            pb = perturb_season(b, s, [m for m in range(12) if int(b.season[0, m]) == s])
            plr, phr, plx, phx, pl0 = run_mix(mix, pb, crops)
        if attn != "joint":
            same = torch.equal(lx, lx2) and torch.equal(hx, hx2)
            ok &= same
            print(f"steps {attn:8s} with / without lr_enc: {'EQUAL' if same else 'DIFFER'}")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            same = torch.equal(l0, mix.lr_trace(lr)[1].float()) if attn == "joint" else True
        ok &= same
        keep_lr = lr.step != s
        keep_hr = torch.repeat_interleave(b.season[bb, tt], hr.seqlens) != s
        a = torch.equal(lx[keep_lr], plx[keep_lr]) and torch.equal(hx[keep_hr], phx[keep_hr])
        moved = (lx[~keep_lr] - plx[~keep_lr]).abs().max().item()
        ok &= a and moved > 0
        print(f"steps {attn:8s} perturb season {s}: other steps {'UNCHANGED' if a else 'CHANGED'}, "
              f"season {s} moved by {moved:.3f}; lr alone = lr_trace: {same}")
        if attn != "joint":         # one image: one month's crops alone move
            m0 = [m for m in range(12) if int(b.season[0, m]) == s][0]
            d = b.ms.as_dict()
            for k in MODS:
                v = d[k].clone()
                v[:, :, :, m0] = torch.randn_like(v[:, :, :, m0].float()).to(v.dtype)
                d[k] = v
            pb = type(b)(MaskedOlmoEarthSample(**d), b.ss, b.season, b.present, b.target, b.frac)
            with torch.no_grad():
                _, _, qlx, qhx, _ = run_mix(mix, pb, crops)
            other = torch.repeat_interleave(tt, hr.seqlens) != m0
            a = torch.equal(lx, qlx) and torch.equal(hx[other], qhx[other])
            moved = (hx[~other] - qhx[~other]).abs().max().item() if (~other).any() else float("nan")
            ok &= a and (moved > 0 or (~other).sum() == 0)
            print(f"steps {attn:8s} perturb month {m0} only: coarse + other months' crops "
                  f"{'UNCHANGED' if a else 'CHANGED'}, month {m0} crops ({int((~other).sum())} tokens) "
                  f"moved by {moved:.3f}")
    # season t alone (T = 1 coarse sample) = its step of the full run (no crops)
    mix = OneWayEncoder(tm, 0, "center", 16, attn="cross_hr").cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lr = mix.embed(b.ss, 16)
        full, _ = mix.tail_multi(lr, [])
        worst = 0.0
        for t in range(4):
            d = {k: (v[:, :, :, t:t + 1] if v.ndim == 5 else v[:, t:t + 1]) for k, v in b.ss.as_dict().items()
                 if v is not None}
            one = mix.embed(MaskedOlmoEarthSample(**d), 16)
            o, _ = mix.tail_multi(one, [])
            ref = full[lr.step == t].float()
            cos = F.cosine_similarity(o.float(), ref, -1).min().item()
            worst = max(worst, 1 - cos)
            print(f"steps season {t} alone vs in the full run: max abs diff "
                  f"{(o.float() - ref).abs().max().item():.4f} (|x| ~{ref.abs().mean():.2f}), "
                  f"cosine min {cos:.6f} (bf16 kernels)")
    ok &= worst < 1e-3
    return ok


def context_check(b):
    """per_step one-way contexts: perturbing season s's composite moves exactly the crops whose
    context holds s (season: their slot; neighbor: + the slot on their month's side; all:
    every slot), computed here from the dates."""
    ok = True
    crops = crops_of(b, 60, seed=3)
    bb, tt = crops[0], crops[1]
    slot = b.season[bb, tt]
    month = b.ms.timestamps[bb, tt, 1].cuda()
    centre = b.ss.timestamps[bb, slot, 1].cuda()
    d = torch.sign((month - centre + 6) % 12 - 6)
    nb = slot + d
    for name in ("terramind_tiny", "terramind_tiny_ctxnb", "terramind_tiny_ctxall"):
        tm = TerraMindOE(name).cuda().eval()
        with torch.no_grad():
            tm.time_proj.weight.normal_(0, 0.5)
        mix = OneWayEncoder(tm, 0, "center", 16, attn="cross_hr").cuda().eval()
        for s_ in range(4):
            with torch.no_grad():
                _, hr, _, hx, _ = run_mix(mix, b, crops)
                _, _, _, phx, _ = run_mix(mix, perturb_season(b, s_, []), crops)
            if tm.context == "season":
                reads = slot == s_
            elif tm.context == "all":
                reads = torch.ones_like(slot, dtype=torch.bool)
            else:
                reads = (slot == s_) | ((nb == s_) & (nb >= 0) & (nb < 4))
            tok = torch.repeat_interleave(reads, hr.seqlens)
            same = torch.equal(hx[~tok], phx[~tok])
            delta = (hx - phx).abs().sum(-1)
            per = torch.zeros(len(reads), device=delta.device).index_add_(
                0, torch.repeat_interleave(torch.arange(len(reads), device=delta.device), hr.seqlens), delta)
            moved = bool((per[reads & (hr.seqlens > 0)] > 0).all())
            ok &= same and moved
            print(f"context {tm.context:8s} perturb season {s_}: {int(reads.sum())}/{len(reads)} crops "
                  f"read it -> {'all moved' if moved else 'SOME DID NOT MOVE'}, others "
                  f"{'UNCHANGED' if same else 'CHANGED'}")
    return ok


def timing(b):
    tm = TerraMindOE("terramind_tiny").cuda().train()
    crops = crops_of(b, 400)
    for per_step in (True, False):
        mix = OneWayEncoder(tm, 0, "center", 16, attn="cross_hr").cuda().train()
        mix.per_step = per_step
        ts = []
        for i in range(8):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, _, lx, hx, _ = run_mix(mix, b, crops, lr_enc_first=True)
            (lx.sum() + hx.sum()).backward()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        print(f"timing per_step={per_step}: {1000 * sorted(ts[2:])[3]:.1f} ms fwd+bwd "
              f"(batch {b.season.shape[0]}, 400 ps8 crops)")


if __name__ == "__main__":
    b = batch(4)
    print("S1 after undoing OlmoEarth's normalization, dB (TerraMind mean -12.6 / -20.3):")
    tm = TerraMindOE("terramind_tiny", pretrained=False).cuda()
    for m in MODS:
        x = getattr(b.ss, m).float()
        raw = (x.index_select(-1, getattr(tm, f"idx_{m}")) * getattr(tm, f"a_{m}") + getattr(tm, f"b_{m}"))
        print(f"  {m}: standardized input mean {raw.mean((0, 1, 2, 3)).cpu().numpy().round(2)} "
              f"std {raw.std((0, 1, 2, 3)).cpu().numpy().round(2)}")
    res = {"ref": ref_check(), "olmo": olmo_check(b), "steps": steps_check(b),
           "context": context_check(b)}
    timing(batch(32))
    print("ALL OK" if all(res.values()) else f"FAILED {[k for k, v in res.items() if not v]}")
