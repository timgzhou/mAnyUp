# figures/

Rule: **paper figures are PDF, named exactly as in `paper/overleaf/figs/` (`NN_` = figure number in the paper, supplement continues the count), flat in `paper/`;
figures for our own understanding are PNG and live outside `paper/`. Never both formats for the
same figure.** Old plots get deleted, not kept.

## paper/ (PDF, Overleaf names)

| File | Script |
|---|---|
| `03_MiSTR-result.pdf` | `python -m exp.viz.datasets_tradeoff --attn cross_hr` |
| `04_Baselines.pdf` | `python -m exp.viz.baselines_params side` |
| `08_spatial_resolution_ablation.pdf` | `python -m exp.viz.shift_grid_tradeoff` |
| `09_patch_size_ablation.pdf`, `10_temporal_resolution_ablation.pdf` | `python -m exp.viz.space_time_ablation` |
| `15_TerraMind-MiSTR.pdf` (appendix: MiSTR on TerraMind, space-only; NOT yet in Overleaf) | `python -m exp.viz.terramind_tradeoff paper` |
| `14_dataset-overview.pdf` (+ `datasets/dataset_table.{md,tex}`, `dataset_stats.json`) | `python -m exp.viz.paper.datasets` |
| `07_MiSTR-sample.pdf` | `python -m exp.viz.paper.selector_figure` (tile 40304@r64c0; other tiles -> png) |
| `05_GEOID.pdf` (one column, round O) | `python -m exp.viz.geoid_trackN tradeoff_col` (two-panel version: `tradeoff` -> geoidchange/01) |
| `12_GEOID-per-position.pdf` (appendix, round O) | `python -m exp.viz.geoid_trackN per_position` -> geoidchange/02, copied |
| `06_GEOID-sample.pdf` (compact, 7 passes), `13_GEOID-sample-full.pdf` (7 passes, all models) | `python -m exp.viz.geoid_tracklong_paper combo=128c32 q=0.08 [compact=1 | extra=64] out=figures/paper/<name>.pdf` (round O, trkO_ s0, EMSR275-1-4_q1, event at pass 16, window -18..+18 d, batch-8 shared budget; budget-range MiSTR S128 & S32 vs fixed S128 / S64 / S32, test; chosen 2026-11-13) |
| `11_GEOID-Cutmix-sample.pdf` (the paper's one CutMix sample, chosen 2026-11-13) | `python -m exp.viz.geoid_cutmix_long_example k=16 rec=EMSR352-1-282_q2 out=figures/paper/11_GEOID-Cutmix-sample` (round-O training: 28 d gap, no ignore, CutMix 10-40 % of passes; 11 passes per row) |
| 01_MiSTR-method, 02_one-way-attention (Figma) | parts in `method/s8m4_qs0.5/30201_r64c0/` from `exp.viz.paper.method_parts`, `oneway_layers` (see `method/README.md`) |

Exception: `method/.../stack_*.png` and `selector/.../single/*.png` are raster *inputs* for the
hand-assembled Figma figures, not figures themselves.

GEOID: 05 + 12 (per position) = round O, in Overleaf 2026-11-13 (12 not yet placed in the .tex); 06 / 13 = round O renders (128c32 q 8 %), in Overleaf with new captions 2026-11-13; 11 (CutMix, round O) copied to Overleaf 2026-11-13 (the second CutMix sample was dropped; 13/14 renumbered to 12/13). 05_GEOID
(score vs compute) is still the old one in Overleaf; its round-N version is `geoidchange/01_tracking_mIoU-floodbIoU_vs_GMAC.pdf`
(`python -m exp.viz.geoid_trackN tradeoff`; two panels, full width -- the Overleaf slot is one column).

## understanding (PNG)

`rst_tradeoff.png`, `simp_tradeoff.png`, `terramind_tradeoff.png` (`python -m exp.viz.terramind_tradeoff`), `selector_gallery/` (selector on each dataset's top
tiles), `sickle/`, `geoidchange/`.
