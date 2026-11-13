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
| `14_dataset-overview.pdf` (+ `datasets/dataset_table.{md,tex}`, `dataset_stats.json`) | `python -m exp.viz.paper.datasets` |
| `07_MiSTR-sample.pdf` | `python -m exp.viz.paper.selector_figure` (tile 40304@r64c0; other tiles -> png) |
| 01_MiSTR-method, 02_one-way-attention (Figma) | parts in `method/s8m4_qs0.5/30201_r64c0/` from `exp.viz.paper.method_parts`, `oneway_layers` (see `method/README.md`) |

Exception: `method/.../stack_*.png` and `selector/.../single/*.png` are raster *inputs* for the
hand-assembled Figma figures, not figures themselves.

GEOID paper figures (05_GEOID, 06_GEOID-sample, 11/12_GEOID-Cutmix-sample*, 13_GEOID-sample-full) come from
`geoidchange/` and are not renamed yet.

## understanding (PNG)

`rst_tradeoff.png`, `simp_tradeoff.png`, `selector_gallery/` (selector on each dataset's top
tiles), `sickle/`, `geoidchange/`.
