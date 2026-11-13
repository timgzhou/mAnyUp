"""train.gpu_data: the GPU-composited batches (manyup.mistr.data) against the CPU loader
(manyup.mistr.data_cpu), the same samples: every input value (bf16, what the model reads), every
mask, timestamp, season slot, present flag, frac and target.

    python -m exp.mistr.check_gpu_data [--tasks pastis biomassters ...] [--n 64]
"""
import argparse

import torch
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample

from exp.common.tasks import TASKS
from manyup.encoders.olmoearth import _to_device
from manyup.mistr.data_cpu import Collate, Paired
from manyup.mistr.data import CompositeOnGPU, RawCollate, RawPaired


def compare(a, b, what):
    """(fields of the two MaskedOlmoEarthSamples) -> report lines; raises on a structural or
    mask/timestamp mismatch."""
    out = []
    for k in MaskedOlmoEarthSample._fields:
        x, y = getattr(a, k), getattr(b, k)
        if x is None and y is None:
            continue
        if (x is None) != (y is None) or x.shape != y.shape:
            raise AssertionError(f"{what}.{k}: {None if x is None else tuple(x.shape)} vs "
                                 f"{None if y is None else tuple(y.shape)}")
        if k == "timestamps" or k.endswith("_mask"):
            assert torch.equal(x.long(), y.long()), f"{what}.{k} differs"
            continue
        d = (x.float() - y.float()).abs()
        out.append(f"{what}.{k}: max |d| {d.max().item():.3g}, "
                   f"{(d > 0).float().mean().item():.2%} of values differ (bf16)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["pastis", "planteur", "biomassters",
                                                   "yieldsat_raw", "pastis_clean",
                                                   "biomassters_clean"])
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    dev = torch.device("cuda")
    for name in a.tasks:
        task = TASKS[name]
        old_ds, new_ds = Paired(task, "val"), RawPaired(task, "val")
        idx = list(range(0, len(old_ds), max(1, len(old_ds) // a.n)))[:a.n]
        old = Collate(task)([old_ds[i] for i in idx])
        rb = RawCollate(task, new_ds.group)([new_ds[i] for i in idx])
        new = CompositeOnGPU(task, new_ds.group, new_ds.parts)(rb)
        lines = []
        for k in ("ms", "ss"):
            o = _to_device(getattr(old, k), dev, torch.bfloat16)
            lines += compare(o, getattr(new, k), k)
        for k in ("season", "present", "frac"):
            assert torch.equal(getattr(old, k).to(dev), getattr(new, k)), f"{k} differs"
        assert torch.allclose(old.target.float().to(dev), new.target.float(), equal_nan=True), \
            "target differs"
        print(f"{name}: {len(idx)} val samples; season/present/frac/target/masks/timestamps "
              f"equal\n  " + "\n  ".join(lines))


if __name__ == "__main__":
    main()
