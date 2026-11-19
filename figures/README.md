# figures/

Rule: **paper figures are PDF, named exactly as in `paper/overleaf/figs/` (`NN_` = figure number in the paper, supplement continues the count), flat in `paper/`;
figures for our own understanding are PNG and live outside `paper/`. Never both formats for the
same figure.** Old plots get deleted, not kept.

## paper/ (PDF, Overleaf names)

| File | Script |
|---|---|
| `03_MiSTR-result.pdf` (round 1 on every dataset = the paper's protocol, 2026-11-15) | `python -m exp.viz.round1_main --paper` |
| `04_Baselines.pdf` (round 1, figure* since 2026-11-16: PASTIS + YieldSAT side by side, 11.5 x 3.3 in at 11 pt; per-panel boxed parameters-added key, titles above the panels, methods + fixed-resolution legends in a column at the right; MiSTR parameter-free, vid-TLDR training-free only, UPA one method at +0, no S6 AnyUp / o4 arm. Single-column PASTIS-only version: `--png`) | `python -m exp.viz.baselines_r1 --side` |
| `08_spatial_resolution_ablation.pdf` | `python -m exp.viz.shift_grid_tradeoff` |
| `09_patch_size_ablation.pdf` (round-1 fixed Tsea S16..S4, = Fig 03's fixed runs), `10_temporal_resolution_ablation.pdf` (legacy S16 runs: round 1 has no T_year/T_acq) — appendix `apx:separate`; single-column 2x2 since 2026-11-15 (combined 09_space-time-grid tried and dropped) | `python -m exp.viz.space_time_ablation` |
| `15_TerraMind-MiSTR.pdf` (appendix `apx:alt-rsfm-init`, fig:terramind; MiSTR on TerraMind, space-only) | `python -m exp.viz.terramind_tradeoff paper` |
| `14_dataset-overview.pdf` (+ `datasets/dataset_table.{md,tex}`, `dataset_stats.json`) | `python -m exp.viz.paper.datasets` |
| `17_Tessera-MiSTR.pdf` (appendix F after fig 15 TerraMind, proposed 2026-11-15; time-only MiSTR on frozen Tessera-v2-small, PASTIS, UNet head, 1 seed; composites fixed curve vs task-tuned-attention MiSTR, 5 pairs) | `python -m exp.viz.tessera_frozen_tradeoff paper` |
| `16_MiSTR-selection-samples.pdf` (appendix `apx:selection-samples`, ONE figure since 2026-11-15, was 16-19 one per dataset: two-row block per dataset, rotated dataset label at the left, YieldSAT's 3 seasons keep the right-hand columns aligned; round-1 MiSTR S8Tsea & S4Tmon q50; tiles PASTIS 40304@r0c0 / PLANTEUR 1013@r64c64 / BioMassters e7d705ff@r64c0 / YieldSAT farm22_field215@r52c-15 with select.input_mask at test time (val refit); Overleaf width 0.94\linewidth on a [p] page) | `python -m exp.viz.selector_gallery_r1 --paper` (tiles in its PAPER dict, labels in SIDE) |
| `21_MiSTR-throughput.pdf` (appendix `apx:throughput` "Measuring MiSTR Throughput", fig:throughput, in Overleaf 2026-11-15; full text width: accuracy vs measured GPU ms/sample on L40S, best batch of 32-256; shared legend at the left, then Tiny PASTIS + Tiny YieldSAT (round 1 s0) + Base PASTIS (`_base_` round s0); Fig 04 hues, fixed points unjoined; baselines in both Tiny panels (PASTIS + YieldSAT; Overleaf updated 2026-11-19)) | `python -m exp.viz.round1_throughput` |
| `22_MiSTR-result-std.pdf` + `22_MiSTR-result-std.tex` (per-point table: NOT in the paper, dropped 2026-11-16; also writes `23_matched-compute.tex` -> table/matched-compute.tex (compute at matched accuracy) and `23_matched-accuracy.tex` -> table/matched-accuracy.tex (accuracy at matched compute, 2026-11-19), both apx:matched-compute; appendix seed spread of fig 03: 1x4 full width, fixed curves mean +- 1 s.e. band, MiSTR stars +- 1 s.e. bars; .tex = table of every point, mean +- s.e., GMACs; 3 seeds, 2026-11-16) | `python -m exp.viz.round1_main_std --paper` |
| `24_one-way-attention-trained.pdf` + `oneway-trained.tex` (appendix `apx:one-way-attention-ablation`, fig:oneway-trained / tab:oneway-trained, NOT in Overleaf yet 2026-11-19, number provisional; single column: PASTIS test mIoU vs test GMACs, one-way (stars) / self- / cross-attention, S16+S8 + S8+S4 x q .125/.25/.5, unjoined 3-seed means, no bars (user 2026-11-19; table has +- s.e.), legend "mixed resolution" vs "fixed resolution"; stage 2 from one shared oracle warm-up per (pair, q, seed); fixed seasonal + monthly curves for context) | `python -m exp.viz.oneway_attn_trained --paper` |
| `25_MiSTR-throughput-tiles.pdf` (appendix `apx:throughput` extension, NOT in Overleaf yet 2026-11-19; Fig 21 style, rows Tiny / Base, columns 64 / 128 / 256 px tiles: test mIoU vs measured L40S ms/sample; tiles = k x k test samples mosaicked, threshold refit on mosaicked val; MiSTR at 128/256 px only pairs dividing 64; Tiny baselines APT + vid-TLDR, runs OOM at batch 1 listed in the log, not drawn) | `python -m exp.viz.tile_throughput` |
| `26_MiSTR-per-sample-compute.pdf` (appendix per-sample compute, NOT in Overleaf yet 2026-11-19; density of high-res tokens per PASTIS test sample, S8+S4 q50 round 1 s0 (Fig 16's run), shaded bins 50/1000/2000/2900 +- 50 tokens; per bin 3 random test samples (seed 0, >= 70 % labelled), sub-columns input (S2 median composite) | label, bins divided by rules (user 2026-11-19); picks in figures/per_sample_compute/info.json; GPU: run via sbatch) | `python -m exp.viz.per_sample_compute` |
| `26_MiSTR-per-sample-compute-{PLANTEUR,BioMassters,YieldSAT}.pdf` (same figure per dataset, 2026-11-19, NOT in Overleaf; same bins except YieldSAT 50/750/1500/2250 (3 tokens/crop, max 2304); regression labels t/ha viridis, one scale per figure + colorbar) | `python -m exp.viz.per_sample_compute --task planteur|biomassters|yieldsat_raw` (GPU: sbatch) |
| `20_flexible-temporal-budget.pdf` (appendix, proposed section on flexible temporal selection budget; season-range PASTIS round 2026-11-15: one checkpoint per pair x q trained with 1 / 1.5 / 2 seasons per picked window, tested at each; vs round-1 fixed curves) | `python -m exp.viz.season_range_tradeoff` |
| `07_MiSTR-sample.pdf` (REMOVED from the main text 2026-11-15, replaced by appendix 16-18; file still in overleaf/figs, unreferenced) | `python -m exp.viz.paper.selector_figure` (tile 40304@r64c0; other tiles -> png) |
| `05_GEOID.pdf` (one column, 3.3x3.0 in, legend right, round O) | `python -m exp.viz.geoid_trackN tradeoff_col` (two-panel version: `tradeoff` -> geoidchange/01) |
| `12_GEOID-per-position.pdf` (appendix, round O) | `python -m exp.viz.geoid_trackN per_position` -> geoidchange/02, copied |
| `06_GEOID-sample.pdf` (compact, 7 passes), `13_GEOID-sample-full.pdf` (7 passes, all models) | `python -m exp.viz.geoid_tracklong_paper combo=128c32 q=0.08 [compact=1 | extra=64] out=figures/paper/<name>.pdf` (round O, trkO_ s0, EMSR275-1-4_q1, event at pass 16, window -18..+18 d, batch-8 shared budget; budget-range MiSTR S128 & S32 vs fixed S128 / S64 / S32, test; chosen 2026-11-13) |
| `11_GEOID-Cutmix-sample.pdf` (the paper's one CutMix sample, chosen 2026-11-13) | `python -m exp.viz.geoid_cutmix_long_example k=16 rec=EMSR352-1-282_q2 out=figures/paper/11_GEOID-Cutmix-sample` (round-O training: 28 d gap, no ignore, CutMix 10-40 % of passes; 11 passes per row) |
| 01_MiSTR-method, 02_one-way-attention (Figma) | parts in `method/s8m4_qs0.5/30201_r64c0/` from `exp.viz.paper.method_parts`, `oneway_layers` (see `method/README.md`) |

Exception: `method/.../stack_*.png` and `selector/.../single/*.png` are raster *inputs* for the
hand-assembled Figma figures, not figures themselves.

GEOID: 05 + 12 (per position) = round O, in Overleaf 2026-11-13 (12 not yet placed in the .tex); 06 / 13 = round O renders (128c32 q 8 %), in Overleaf with new captions 2026-11-13; 11 (CutMix, round O) copied to Overleaf 2026-11-13 (the second CutMix sample was dropped; 13/14 renumbered to 12/13). 05_GEOID
(score vs compute, one-column `tradeoff_col`: legend right, metric names inside panels) copied to Overleaf 2026-11-15;
the two-panel full-width version is `geoidchange/01_tracking_mIoU-floodbIoU_vs_GMAC.pdf` (`python -m exp.viz.geoid_trackN tradeoff`).

## understanding (PNG)

`rst_tradeoff.png`, `simp_tradeoff.png`, `terramind_tradeoff.png` (`python -m exp.viz.terramind_tradeoff`), `tessera_frozen_simple.png` (UNet, composites vs task-tuned MiSTR), `tessera_frozen_tradeoff.png` + `_grid.png` (frozen Tessera time-only MiSTR, 3 heads; grid = heads x pairs, zoomed: `python -m exp.viz.tessera_frozen_tradeoff`), `selector_gallery/` (selector on each dataset's top
tiles), `sickle/`, `geoidchange/`, `selector_samples/` (10 random test tiles per dataset, MiSTR S6Tsea & S3Tmon q25: `python -m exp.viz.selector_samples`), `selector_gallery_r1/` (best tiles by the old gallery rules, MiSTR S8Tsea & S4Tmon q50, `ranking.txt`: `python -m exp.viz.selector_gallery_r1 [--redraw]`).
