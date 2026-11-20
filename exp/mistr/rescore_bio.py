"""BioMassters checkpoints re-scored with the benchmark's own metric (2026-11-16).

The BioMassters paper / challenge score = RMSE per 256 x 256 chip over its NON-ZERO label pixels,
averaged over chips (Nascetti et al. 2023, sec. Results; supplementary: "Pixels with a value of
zero are not included in the scoring"). Ours (train.py) = RMSE pooled over every pixel of the
64 x 64 tiles, zeros included (~27% of label pixels are 0). Same predictions, four scores:

  pooled_all       ours (must reproduce the results csv's test_primary)
  pooled_nonzero   pooled, zero labels dropped
  chip_nonzero     the benchmark metric: per chip (its 16 tiles, TileStoreDataset.native_of) over non-zero pixels,
                   mean over chips with any
  chip_all         per chip with zeros, mean over chips

    python -m exp.mistr.rescore_bio --runs <stem> [...] --out results/biomassters/rescore.jsonl
Appends one JSON line per run; runs already in --out are skipped (resumable).
"""
import argparse
import json
from pathlib import Path

import torch

from exp.common.tasks import AGBM_MEAN, AGBM_STD
from exp.mistr.diagnose_warmup import load_run, make_selector
from exp.mistr.train import step
from manyup.mistr.baselines import build_selector_for
from manyup.mistr.data import RawPaired, gpu_loader


def chip_index(task, split: str) -> list[str]:
    """Each tile's native 256 x 256 chip, in loader order (the tile store's index)."""
    raw = RawPaired(task, split).ds
    return [raw.native_of(i)[0] for i in range(len(raw))]


@torch.no_grad()
def score(model, sel, dl, chip_of: list[str]) -> dict:
    """Every batch of dl through step(model, sel): the four RMSEs + test crops per sample."""
    model.eval()
    for m in sel.modules():
        m.eval()
    S = {k: 0.0 for k in ("sse", "n", "sse_nz", "n_nz", "crops")}
    chips: dict[str, list[float]] = {}         # chip -> [sse all, n all, sse nz, n nz]
    i0 = 0
    for batch in dl:
        pred, _, nc = step(model, sel, batch)
        pred = pred[:, 0].float() * AGBM_STD + AGBM_MEAN
        y = batch.target.cuda().float() * AGBM_STD + AGBM_MEAN
        se = (pred - y) ** 2
        nz = (y.abs() > 1e-3).float()
        B = y.shape[0]
        per = torch.stack([se.flatten(1).sum(1), torch.full((B,), float(se[0].numel()),
                                                             device=se.device),
                           (se * nz).flatten(1).sum(1), nz.flatten(1).sum(1)], 1).cpu().tolist()
        for b in range(B):
            c = chips.setdefault(chip_of[i0 + b], [0.0, 0.0, 0.0, 0.0])
            for k in range(4):
                c[k] += per[b][k]
        S["sse"] += se.sum().item(); S["n"] += se.numel()
        S["sse_nz"] += (se * nz).sum().item(); S["n_nz"] += nz.sum().item()
        S["crops"] += nc
        i0 += B
    if i0 != len(chip_of):
        raise RuntimeError(f"{i0} predictions for {len(chip_of)} tiles")
    ch_nz = [(c[2] / c[3]) ** .5 for c in chips.values() if c[3] > 0]
    ch_all = [(c[0] / c[1]) ** .5 for c in chips.values()]
    return {"pooled_all": (S["sse"] / S["n"]) ** .5,
            "pooled_nonzero": (S["sse_nz"] / S["n_nz"]) ** .5,
            "chip_nonzero": sum(ch_nz) / len(ch_nz), "chip_all": sum(ch_all) / len(ch_all),
            "chips": len(chips), "chips_nonzero": len(ch_nz), "crops_per_sample": S["crops"] / i0}


def rescore(stem: str, split: str = "test") -> dict:
    cfg, task, model, st = load_run(stem)
    if not task.name.startswith("biomassters"):
        raise ValueError(f"{stem}: task {task.name}")
    chip_of = chip_index(task, split)
    bs = cfg.train.batch_size or task.batch_size[16]
    dl = gpu_loader(task, split, bs, 8, False)
    b0 = next(iter(dl))
    ex = (b0.ms, b0.ss)
    sel = (build_selector_for(task, cfg, model, ex) if cfg.fixed
           else make_selector(task, cfg, model, ex, st))
    r = score(model, sel, dl, chip_of)
    r.pop("crops_per_sample")
    return {"run": stem, **r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/biomassters/rescore.jsonl")
    a = ap.parse_args()
    out = Path(a.out)
    done = ({json.loads(line)["run"] for line in out.read_text().splitlines() if line.strip()}
            if out.exists() else set())
    for stem in a.runs:
        if stem in done:
            continue
        r = rescore(stem, a.split)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}),
              flush=True)
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
