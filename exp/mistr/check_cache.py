"""Stored composites (manyup.mistr.cache) against the live GPU loader, batch by batch in split
order: every field of every batch compared; bf16 inputs counted by how many elements differ and
by how much (in bf16 ulps). Also times both loaders.

    python -m exp.mistr.check_cache --task planteur --split val [--batches 0 (all)]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from manyup.mistr import cache  # noqa: E402
from manyup.mistr.data import gpu_loader  # noqa: E402


def fields(b):
    out = {"season": b.season, "present": b.present, "target": b.target, "frac": b.frac}
    for k, s in (("ms", b.ms), ("ss", b.ss)):
        for n, x in s.as_dict().items():
            if x is not None:
                out[f"{k}.{n}"] = x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--batches", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    task = TASKS[a.task]
    os.environ["MISTR_NO_CACHE"] = "1"
    live = gpu_loader(task, a.split, a.bs, 8, False)
    del os.environ["MISTR_NO_CACHE"]
    cached = cache.CachedLoader(task.name, a.split, a.bs, False)
    stats, n, exact_other = {}, 0, True
    t_live = t_cache = 0.0
    it_l, it_c = iter(live), iter(cached)
    while True:
        t0 = time.perf_counter()
        try:
            bl = next(it_l)
        except StopIteration:
            break
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        bc = next(it_c)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        t_live, t_cache = t_live + t1 - t0, t_cache + t2 - t1
        fl, fc = fields(bl), fields(bc)
        if fl.keys() != fc.keys():
            raise SystemExit(f"fields differ: {sorted(fl)} vs {sorted(fc)}")
        for k in fl:
            x, y = fl[k], fc[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise SystemExit(f"{k}: {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
            s = stats.setdefault(k, [0, 0, 0])
            s[0] += x.numel()
            if x.dtype == torch.bfloat16:
                d = (x.view(torch.int16).int() - y.view(torch.int16).int()).abs()
                s[1] += int((d > 0).sum())
                s[2] = max(s[2], int(d.max()))
            else:
                ne = x != y
                if x.is_floating_point():           # (NaN targets: unlabelled pixels)
                    ne &= ~(x.isnan() & y.isnan())
                if ne.any():
                    s[1] += int(ne.sum())
                    exact_other = False
        n += 1
        if a.batches and n >= a.batches:
            break
    print(f"{a.task}/{a.split}: {n} batches; live {1000 * t_live / n:.0f} ms/batch, "
          f"cached {1000 * t_cache / n:.0f} ms/batch")
    for k, (tot, diff, ulp) in sorted(stats.items()):
        print(f"  {k:28s} {diff:>10d} / {tot:<12d} differ ({100 * diff / tot:.4f}%)"
              + (f", max {ulp} ulp" if ulp else ""))
    print("non-bf16 fields EQUAL" if exact_other else "non-bf16 fields DIFFER")


if __name__ == "__main__":
    main()
