"""GMACs of the GEOID paper baselines per 512-px quadrant (= their tiled test: 4 non-overlapping 256-px windows),
counted with torch.utils.flop_counter on the model exactly as paper_baselines.py builds it. MACs = FLOPs / 2.

    python -m exp.geoidflood.baseline_flops   (paper venv) -> results/geoidflood_baselines/flops.csv
"""
import copy
import sys

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

from exp.geoidflood.paper_baselines import CFG, REPO, swap_rtc

sys.path.insert(0, str(REPO / "src"))
import geoid_flood.models  # noqa: F401,E402
from geoid_flood.tasks.flood_segmentation import FloodSegmentationTask  # noqa: E402

rows = []
for cfg in CFG:
    y = yaml.safe_load(open(REPO / "configs/fusion" / f"{CFG[cfg]}.yaml"))
    d = y["data"]["init_args"]
    mods = d.get("modalities_pre", d.get("modalities", ["s1grd"]))
    nch = 10 * ("s2l2a" in mods) + 2 * ("s1grd" in mods) + 2
    ia = copy.deepcopy(y["model"]["init_args"])
    ia["model_args"] = swap_rtc(ia["model_args"])
    for k in ("scheduler_hparams", "optimizer_hparams", "lr_overrides", "lr"):
        ia.pop(k, None)
    for k in ("plot_on_val", "tiled_inference_on_validation", "tiled_inference_on_testing"):
        ia[k] = False
    m = FloodSegmentationTask(**ia).model.eval()
    x = torch.zeros(4, nch, 256, 256)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    g = fc.get_total_flops() / 2 / 1e9
    enc = sum(p.numel() for n, p in m.named_parameters() if "encoder" in n or "backbone" in n) / 1e6
    tot = sum(p.numel() for p in m.parameters()) / 1e6
    rows.append(f"{cfg},{nch},{g:.2f},{tot:.1f},{enc:.1f}")
    print(rows[-1], flush=True)
open("results/geoidflood_baselines/flops.csv", "w").write("cfg,in_ch,gmac_per_quadrant,params_M,enc_params_M\n" + "\n".join(rows) + "\n")
