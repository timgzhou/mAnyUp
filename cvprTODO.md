# CVPR TODO

Shared task list across Claude Code sessions. Check items off as they land; keep entries short.

## 1. OlmoEarth Base (appendix)
- [ ] Plot the PASTIS Base results (15/17 runs) as an appendix figure: MiSTR above the curves, same trend as tiny
- [x] Decided: skip the two missing budget-1/2 runs (S10+S5, S12+S6, OOM on L40S)

## 2. BioMassters training
Question: was MiSTR at or below the seasonal curve because of undertraining?
- [x] Round 1: fixed models still improving at 20 epochs; MiSTR from 20-ep fixed + 20 gains 0.16-0.65 RMSE
- [ ] Init from near-converged (60-ep) fixed Tsea, MiSTR +40 epochs, +40 seasonal controls (`logs/launch_bio_init60.sh`, running)
- [ ] Compare with the 60-ep bases and the +40 controls; decide on monthly +40 controls; update the BioMassters panel of fig 03

## 3. Throughput figures
- [ ] Polish the time-axis tradeoff figure (`exp/viz/round1_tradeoff.py --x ms`)
- [ ] New profiling runs on the other datasets and checkpoints (`exp/bench/mistr_throughput.py`)

## 4. Baselines presentation
- [ ] Choose the baseline plot format: MiSTR's GMACs edge AND real speed (FlashAttention) vs vid-TLDR (dense attention maps, ~5x slower at equal GMACs, OOM at batch >= 128)

## 5. PASTIS nodata (-10000 frames in the monthly means, train + test)
- [x] Test-subset check: corruption hurts every model about equally; season-2 picks dominate on clean tiles too
- [ ] `pastis_clean` control running (fixed S6Tmon, MiSTR S6+S3 q.25/.5, `logs/launch_pastis_clean_ctrl.sh`): does MiSTR's gap to S6Tmon close, and do picks spread across seasons?
- [ ] If it matters: move every PASTIS run to `pastis_clean` in the next full round

## 6. One vs two seasons per window (time selection)
Question: is a second season per picked window worth more than more windows? (PASTIS S8+S4, warm from round-1 q.25 + 50 ep @3e-3, `logs/launch_twostep_ctrl.sh`; scorers `select.when attention2 / anchor` in `manyup/mistr/selection.py`)
- [x] Same windows (12.5%): 2nd season +.009 (1 season .5584 @15.7 GMACs -> attention2 .5675 @23.0)
- [x] Same crops: attention2 at 12.5% windows ties 1 season at 25% (.5686 @22.4); single seed
- [ ] `anchor` (top-attended + most-disagreeing season) still running (job 7607421): does it beat attention2?
- [ ] If either is ahead at matched cost: same 3-run comparison on BioMassters (the swap test favoured a 2nd season most there), then seeds
- Context (dropped): disagreement / joint (window, season) scorers lose to attention at matched cost (swap + trained, 2026-11-14)

## 7. TerraMind space-only MiSTR (appendix `apx:alt-rsfm-init`, fig `15_TerraMind-MiSTR.pdf`)
- [x] Rounds 5+6: space-only (crop_time=season) above the fixed seasonal curve on PASTIS/PLANTEUR/BioMassters/YieldSAT; only BioMassters S12+S6 below
- [ ] Fixed S2Tsea on PLANTEUR/BioMassters/YieldSAT (running); then `measure_test_cost`, redraw (`python -m exp.viz.terramind_tradeoff paper`), check S4+S2 vs S2
- [ ] Draft appendix text in chat (space-only, oracle warm-up, 1-seed caveat, Bio S12+S6 exception); get OK, then write X_suppl.tex + copy the PDF to overleaf/figs
- [ ] Decide seeds: keep 1 seed + say so in the caption, or +2 seeds on fixed curves (~25-35 GPU-h) / also MiSTR (~3x)
- [ ] Bio S12+S6 below curve: geometry quirk (12 px doesn't tile 64 evenly)? Compare with OlmoEarth S12+S6 on Bio (analysis only)
- [ ] Optional footnote: monthly crops / cross-season context / joint (rounds 1-2) + PASTIS month series add little for a single-time model
