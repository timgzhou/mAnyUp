# Appendix TODO

Open appendix work before the appendix deadline. Done items are deleted, not crossed out (history: git / memory).
Items 1, 2, 4 (one-way ablation, seeds, one protocol everywhere) closed 2026-11-19/20.

## 3. Efficiency at scale (reviewer point 5)
Tile-size latency figure dropped (Fig 21 is enough); per-sample compute spread is in App. F.1.
- [ ] (b) Peak memory: `peak_mem_gb` / `peak_mem_run_gb` measured in `results/pastis/throughput_tile.csv` (training
      peak in the logs, "peak mem ... GB"); decide whether App. E reports it
- [ ] (d) Base PASTIS at finer resolution (seed 0; batch 16 + warm-up 10, unlike the older Base points -> say so):
      S8+S4 q12.5 60.0@160, q25 60.1@219; S6+S3 q12.5 62.3@357, q25 63.2@527; S4+S2 q12.5 63.4@1059; S10+S5 q50
      61.3@237; S12+S6 q50 58.9@162; fixed S6Tsea 59.6@234, S4Tsea 61.8@658, S8Tmon 62.0@399, S6Tmon 64.2@1011 (best).
      Two-season S6+S3 adds nothing. Decide whether / how App. E uses them. SOTA claims need the official PASTIS
      protocol (ours = 64 px tiles of fold 5)

## 5. DailyWildfireCAN (arXiv:2611.14207): MiSTR on next-day wildfire spread
Authors' protocol only: 90 m grid, 256 px tiles, 3-day window, AUC-PR on test easy / medium / hard; published U-TAE
.352/.306/.259, OlmoEarth (frozen, mono-temporal) .277/.221/.183. Our S1/S2 fetch task is dropped (smoke / cloud,
timing); the fetched 1.5 TB stays on aip-gpleiss for now.
- Current best (FireViT from scratch, seed 0, `results/wildfire/vit.csv`, `scripts/slurm/wildfire_fixed.sh`): fire-state
  branch in the head ("mask"): p8 .280/.234/.213 @ 62 GMACs = p16 .278/.233/.227 @ 9.2 > dilation heuristic .178/.166,
  >= paper OE, < U-TAE. A finer patch adds nothing once the head sees the fire state at full res
- [ ] Go / no-go for MiSTR: no spatial headroom at p16 -> p8 so far; check temporal headroom (longer causal windows,
  - user 2026-11-20: target = beat FIXED-RES models (not U-TAE); stay with a from-scratch ViT (no OlmoEarth); go temporal:
    all past days, causal in time (as GEOID). Fire map input = theirs (ch 48 accumulated mask, = their loader, checked).
  - SEQ MODEL LAUNCHED 2026-11-20 (exp/wildfire/seq.py, scripts/slurm/wildfire_seq.sh): history = all split input days
    of the tile up to the sample's last input day (cap K), causal attention, prediction after every day, time code =
    day offset; scored on the authors' 3-day samples (last-step label == theirs, checked). p16 mask K16 + K3 control,
    bs 4, 20 ep -> results/wildfire/seq.csv. Eval history mean 11-13 days (cap 16 binds for ~half).
  - SEQ RESULT 2026-11-21 (test e/m/h): K16 .253/.207/.205 (best ep 18) > K3 .215/.182/.151 (same code) -> history helps
    +.03-.05, but both < old 3-day p16 mask .278/.233/.227. Seq recipe loses ~.06 at equal history: val AUC-PR peaks
    early (K3 .192 @ ep6, K16 .187 @ ep10) while val loss keeps falling -> val-loss ckpt picks late, worse epochs.
  - RECIPE FIX LAUNCHED 2026-11-21: seq_p16_mask_K16_bs4_h3_dstep (--min_hist 3: supervise steps with >= 3 days;
    --loss step: dice per step), saves + scores both val-loss and val-AUC-PR (_selauc) checkpoints; target > .278/.233/.227.
  - RECIPE FIX RESULT 2026-11-22: WORSE. val-loss ckpt (ep13) .208/.202/.213, val-AUC ckpt (ep8) .220/.184/.134; val AUC-PR
    swings .12-.20 epoch to epoch. Per-step dice likely the culprit (empty-target days -> dice punishes any positive).
      T = 8 / 16 from the continuous events) before building anything, else drop the item
- [ ] If go: GEOID tracking protocol (tiletrack.py: causal attention, cost up to the predicted day), joint pair-entropy
      selector vs a fire-front (burn-mask dilation) selector; AUC-PR on all three test splits vs fixed + U-TAE + OE, GMACs

## 6. U-TAE and TSViT on the four main datasets (appendix only, not fig 03)
Generic U-TAE trainer exists (`exp/utae/train.py`, `Task.utae` for all four); no generic result yet. TSViT not in the
repo: port official DeepSatModels TSViT into third_party (check license).
- [ ] U-TAE: lr {1e-3, 3e-4} on val, 100 ep (Bio 20), seed 0, then 3 seeds at the best lr; same 64 px tiles, splits,
      metrics as fig 03; every raw acquisition as input (its native design) -> say so in the caption
- [ ] TSViT: same tiles, monthly composites (fixed T); pick a patch size that fits memory at 64 px and report it
- [ ] GMACs per SITS with fig 03's counter; appendix table (score, GMACs, params) or points on fig 03's axes.
      Message = accuracy-compute position, not a win everywhere (U-TAE is strong and cheap on PASTIS)

## 7. Main text <-> appendix consistency (standing; main text FROZEN)
After every appendix edit and once more before the deadline; fix mismatches on the appendix side, propose first.
- [ ] Every main-text (sec/0-7) ref to an appendix section / figure / table points at content that supports the sentence
- [ ] Every number the main text quotes from the appendix matches the appendix and its source

## 8. App. K (GEOID-Flood): matched training budget
Done and pushed: 28-ep fixed models (3 seeds for S32), App. K text, fig 12 training-matched, fig 13 samples;
14+14 oracle-warm-up MiSTR was worse than the warm start (paper unchanged).
- [ ] Recheck App. K numbers against the main-text quotes (item 7)

## 9. Label-oracle warm-up vs one-way attention from epoch 0
Round-1 runs, test mIoU, warm-up (3 seeds) vs none (mean +- s.e.): PASTIS S16+S8 49.70+-.01 vs 49.02+-.23 (2 seeds),
S8+S4 56.09+-.13 vs 56.21+-.08; PLANTEUR S16+S8 35.19+-.17 vs 34.06+-.21, S8+S4 37.26+-.08 vs 37.47+-.29 -> warm-up
+0.7 / +1.1 at S16+S8, tie at S8+S4. No warm-up reads less (and less locally) from the coarse tokens (attention probe,
`exp.viz.warmup_attn_summary`; needs a round-1 regex for the new runs).
- [ ] Decide: appendix subsection under the section the main text cites (no new \section), accuracy table (+- s.e.)
      + attention ratios
