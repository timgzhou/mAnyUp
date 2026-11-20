# CVPR TODO

Shared task list across Claude Code sessions. Check items off as they land; keep entries short.

## 1. OlmoEarth Base (appendix)
- [ ] Plot the PASTIS Base results (15/17 runs) as an appendix figure: MiSTR above the curves, same trend as tiny
- [x] Decided: skip the two missing budget-1/2 runs (S10+S5, S12+S6, OOM on L40S)

## 2. Paper protocol + seed repeats
- [x] DECIDED 2026-11-15 (user): the paper uses the round-1 protocol on every dataset, BioMassters included (OlmoEarth init, oracle warm-up 50 / Bio 10 ep then selector, 100 / Bio 20 ep, lr 1e-3; = 4_results.tex:44-46). Fig 03 = `python -m exp.viz.round1_main --paper` (round 1 only; the Bio fixed-init swap is gone)
- [x] BioMassters rescue rounds CLOSED (fixed inits, init60, coarse/fine losses, select warm-up, A+L, frozen blocks, last-2 blocks): none beats the seasonal curve at S12+S6 or finer; cause = coarse-pass drift. Code + launchers in `archive/bio_arms_2026-11-15/`
- [ ] Seeds 1 + 2 of every fig-03 run: LAUNCHED 2026-11-16 (248 chains / 1158 jobs, no throttle, L40S as seed 0; `logs/launch_seeds12_2026-11-16.log`); configs verified = seed 0 except seed, FAST training check passed (`exp/mistr/check_fast_train.py`); ~220-300 GPU-h/seed. Then redraw `python -m exp.viz.round1_main --paper`
- [ ] Paper text: MiSTR freezes the encoder for 20% of the warm-up (10 / Bio 2 ep), fixed for 20% of all epochs; + the warm-up `\todo` at 4_results:46
- [ ] Bio warm-up 5+15 pilot (2026-11-15, user: 10+10 likely too long): round-1 recipe, train.warmup_epochs=5, S16+S8 `c0baa989` + S12+S6 `9c02249b` q.25 seed 0 (`logs/launch_bio_w5_2026-11-15.log`); vs round-1 10+10 36.36 / 34.80. If better -> full Bio grid (18 runs) under 5+15 (protocol change: paper text + seeds)
- [x] One-way warm-up pilot -- DONE 2026-11-18, keep round 1 (PASTIS -0.6..-1.3 mIoU with one-way warm-up, Bio ties; appendixTODO item 1) (2026-11-16, user: candidate official method, big training saving; `logs/launch_ow_warmup.sh`, log `logs/launch_ow_warmup_2026-11-16.log`), PASTIS + Bio, S16+S8 / S12+S6, seed 0. OW = round-1 recipe + warmup_attention=one_way only, q.25 (tag `woracle<E>-ow`). SH = shared stage 1: `train.warmup=select` (oracle where at q.25, attention when = 1 season) one-way, stage-1-only run (`wselect<E>-ow_ep<E>`, last epoch saved) -> stage 2 per q .125/.25/.5 via init_from (`_warm_ep50` / `_warm_ep10`, afterok on stage 1). Compare vs round 1 at each q + training hours (stage 1 counted once per pair). If SH ties: switch the protocol before seeds 1+2 (paper text 4_results:44-46)
- [ ] BioMassters metric/loss check (2026-11-16, user): paper/challenge score = per-256-chip RMSE over NON-ZERO label pixels, mean over chips; baselines clip labels at 400 (U-TAE) / 99.9th pct / Huber. Ours = pooled RMSE incl. zeros (27% of label px are 0), plain MSE (labels to 4606 t/ha; >400 = 0.2% px, ~7-8% of squared dev). Re-score of the 31 round-1 seed-0 ckpts with `exp/mistr/rescore_bio.py` (jobs 7676179-81 -> results/biomassters/rescore_part{0,1,2}.jsonl; smoke: S16Tsea pooled 38.32 = csv, chip_nonzero 42.59). Bio seed-1/2 S6+S3 q50 links 4-6 HELD (scontrol release 7645143-45 7645153-55). Then: retrain decision; temporal pilot (stage-1-only round-1 warm-up + 1-season control + season-range stage 2, S16+S8/S12+S6 q.25) waits on it. RE-SCORE DONE (31/31): metric doesn't rescue Bio -- MiSTR above the seasonal curve 12/18 (pooled) vs 11/18 (benchmark chip_nonzero), mean margin +0.18 -> +0.06 RMSE; zeros change nothing, per-chip averaging costs MiSTR ~0.1-0.2. CLIPPED-LOSS TEST launched 2026-11-16 17:30: task biomassters_clip (no loss + no oracle loss on labels > 400 t/ha; selection.LABEL_HI), fixed S16-S8 Tsea + MiSTR S16+S8 / S12+S6 q.25 seed 0 (`logs/launch_bio_clip.sh`)

## 3. Throughput figures
Throughput shown on PASTIS only (BioMassters training too slow / unsettled).
- [x] PASTIS UPA throughput: upa-pred S16/S12/S8 = 6.1 / 5.1 / 6.6 samples/s (best of 32-256; MiSTR ~700). The 3 UPA-feature runs have no checkpoint (not benchmarkable)
- [ ] Polish the PASTIS time-axis tradeoff figure (`exp/viz/round1_tradeoff.py --x ms`)
- [ ] Later: fixed res vs MiSTR throughput on flood detection (no baselines applicable)

## 4. Baselines presentation
- [ ] Choose the baseline plot format: MiSTR's GMACs edge AND real speed (FlashAttention) vs vid-TLDR (dense attention maps, ~5x slower at equal GMACs, OOM at batch >= 128)

## 5. PASTIS nodata (-10000 frames in the monthly means, train + test)
- [x] Test-subset check: corruption hurts every model about equally; season-2 picks dominate on clean tiles too
- [ ] `pastis_clean` control running (fixed S6Tmon, MiSTR S6+S3 q.25/.5, `logs/launch_pastis_clean_ctrl.sh`): does MiSTR's gap to S6Tmon close, and do picks spread across seasons?
  - fixed S6Tmon clean .5986 (round 1 .5913, +.007); MiSTR q.25 clean .5854 (round 1 .5831, +.002) -> gap to S6Tmon widens (-.008 -> -.013); q.5 at epoch 46/100; picks per season still to count
- [ ] If it matters: move every PASTIS run to `pastis_clean` in the next full round

## 6. One vs two seasons per window (time selection)
Question: is a second season per picked window worth more than more windows? (PASTIS S8+S4, warm from round-1 q.25 + 50 ep @3e-3, `logs/launch_twostep_ctrl.sh`; scorers `select.when attention2 / anchor` in `manyup/mistr/selection.py`)
- [x] Same windows (12.5%): 2nd season +.009 (1 season .5584 @15.7 GMACs -> attention2 .5675 @23.0)
- [x] Same crops: attention2 at 12.5% windows ties 1 season at 25% (.5686 @22.4); single seed
- [x] `anchor` (top-attended + most-disagreeing season) at 12.5% windows: .5734 @23.1 = +.005 vs the 25% control, +.006 vs attention2 (single seed; all scorers in this protocol span .569-.573)
- [x] `anchor` selection cost checked: 3.6 ms/batch vs 1.8 for attention2 (~1.5% of a 135 ms step); the 3x slower run was node kn122 (contention), not the code
- [x] Season-range PASTIS round (all 18 done 2026-11-15; launched 2026-11-15, jobs 7616175-238, 18 runs = 6 pairs x q 1/8, 1/4, 1/2, from scratch, round-1 protocol): training draws 1 / 1.5 / 2 seasons per batch (`select.extra_steps_choices=0,0.5,1`, extra season = anchor pick `select.extra_pick=disagree`); each checkpoint tested at 1, 1.5, 2 seasons (`train.eval_percentages=q:0.5,q:1`); names `..._xset0-0.5-1_xdis_...`
- [x] Compared with round 1 at matched crops/GMACs: coarse pairs (S16+S8 .. S12+S6, S8+S4 q1/4) 2 seasons LOSE to 2x windows (-.002..-.014); fine end WINS: S6+S3 q1/8 +.004, q1/4 +.009, S8+S4 q1/2 2 seasons .588 @89 > round-1 S6+S3 envelope; S6+S3 q1/2 1.5 seasons .604 @193 > fixed S6Tmon .591 @182 (first MiSTR above the finest fixed). 1-season setting drops at q1/2 on coarse pairs (-.004..-.010), holds on S6+S3
- [x] Plot: `figures/season_range_tradeoff.png` (`python -m exp.viz.season_range_tradeoff`, 1 panel per pair): tested at 1.5 seasons = frontier on S10+S5 / S8+S4 / S6+S3, ~ties S14+S7 / S12+S6, below on S16+S8
- [x] Appendix written (user OK 2026-11-15): `apx:flexible-time-budget` at the end of X_suppl.tex, fig `20_flexible-temporal-budget.pdf` (`python -m exp.viz.season_range_tradeoff`); takeaway = number of seasons is the practitioner's choice, 1.5 seasons spends extra compute best, 52/54 MiSTR points above both fixed curves (2 S14+S7 within .006 of S8Tsea)
- [ ] Optional: +2 seeds S6+S3 (~6 GPU-h) to back '60.4 vs 59.1 S6Tmon' in apx:flexible-time-budget
- [x] Dropped: BioMassters warm comparison (PASTIS settled it; appendix is PASTIS-only)
- Context (dropped): disagreement / joint (window, season) scorers lose to attention at matched cost (swap + trained, 2026-11-14)

## 7. TerraMind space-only MiSTR (appendix `apx:alt-rsfm-init`, fig `15_TerraMind-MiSTR.pdf`)
- [x] Rounds 5+6: space-only (crop_time=season) above the fixed seasonal curve on PASTIS/PLANTEUR/BioMassters/YieldSAT; only BioMassters S12+S6 below
- [x] Fixed S2Tsea all done + plotted (2026-11-15): S4+S2 beats fixed S2 at 4-6x fewer GMACs on PLANTEUR, Bio (q50), YieldSAT (q25); fig copied to overleaf
- [x] Appendix section written to X_suppl.tex + fig 15 copied (2026-11-15); \todo left for the PLANTEUR/Bio S2 update; footnote on monthly crops folded into the text
- [ ] Decide seeds: keep 1 seed + say so in the caption, or +2 seeds on fixed curves (~25-35 GPU-h) / also MiSTR (~3x)
- [ ] Bio S12+S6 below curve: geometry quirk (12 px doesn't tile 64 evenly)? Compare with OlmoEarth S12+S6 on Bio (analysis only)

## 8. YieldSAT input mask (never pick windows without S2 input)
Question: does masking off-field windows help? Round-1 YieldSAT MiSTR spends 33 % of picks on windows with < 25 % S2 input (outside the field polygon / padding) and 54 % on mostly unlabelled windows; the old gallery hid it by curation (12/1081 tiles qualified). `select.input_mask` in `manyup/mistr/selection.py` (default off, tag `_inmask`)
- [x] Test-time off vs on, 18 round-1 runs, val refit (job 7611690, `exp/mistr/eval_input_mask.py` -> `results/yieldsat_raw/input_mask_swap.csv`): GMACs x0.82 (crops x0.89), RMSE +.0024 on average (on better 7/18) -> off-field crops were wasted compute, not hurting RMSE; small leftward shift, no accuracy gain
- [ ] Decide: retrain with `select.input_mask=1` (seed 0 first; training sees the masked picks) to see if accuracy follows, or keep as a compute-only note / drop

## 9. One-way attention mechanistic analysis (appendix table)
Questions: how much do fine tokens read seasonal (coarse) context; attention split over this month's fine / this season's coarse / other months' fine / other seasons' coarse tokens; how much the decoder relies on or overrules the crops (`exp/mistr/mech_probe.py` -> `results/<task>/mech_attn.csv`, `mech_decoder.csv`; one-way => output = (1-w) coarse + w crop exactly)
- [x] Probe runs, round-1 q.25 seed 0: PASTIS S16+S8 + S8+S4, PLANTEUR / BioMassters / YieldSAT S16+S8 (all 5 done 2026-11-14)
- [x] PASTIS S16+S8: coarse mass .50 ~ key share; masking other seasons' coarse tokens -.026 mIoU vs this season's -.005; own-crop-only below the coarse pass; decoder w ~.73, near-fixed blend (barely tracks which side is right)
- [x] Appendix written (user OK 2026-11-15): section `apx:one-way-attention-ablation` renamed "One-Way Attention: Ablation and Analysis", subsections `apx:one-way-analysis` + `apx:one-way-decoder`, tables `table/oneway-attn.tex` / `table/oneway-decoder.tex` (standalone compile, no overfull)
- [ ] Draft in Overleaf (2026-11-15): one-way vs full self-attention cost table `table/oneway-cost.tex` + 2 sentences (PASTIS S8+S4 q.25: 22.9 vs 37.2 GMACs, 2nd pass 2.1x cheaper; `exp/mistr/oneway_cost.py`); optional: add the trained ablation's accuracy column
- [x] Appendix selector samples 16-19 (PASTIS / PLANTEUR / BioMassters / YieldSAT) in Overleaf `apx:selection-samples`; YieldSAT uses the input mask at test time (redo if the mask is retrained)
- [ ] Mask design flaw: masked windows (~60 % on YieldSAT) sit in the threshold table, so at q50 every field window is picked; fit q over windows with input only before any retraining

## 10. Tessera time-only MiSTR (pixel time-series RSFM, PASTIS)
- [x] Repo + v2 checkpoints fetched, design + frozen linear probe (2026-11-15): raw .47 > mon .42 > sea .32; attention-picked season > random, fixed Apr-Jun strong
- [x] Frozen pipeline (377fec9): per-pixel window selection, sea>mon / sea>raw / mon>raw, b 1/1.5/2(/3), one-way (+joint ablation), UNet head on cached embeddings
- [x] Stage A fixed round done 2026-11-15 (UNet): sea .545 @433, mon .621 @1271, semi .632, uni24 .644, raw .650 @5540 GMACs; MiSTR stage (32 jobs) running; per-pixel linear + MLP heads added (heads on all caches)
- [x] Stage A MiSTR round done 2026-11-15: attn > rand > low, but fixed dataset-level windows beat per-pixel attn; UNet sea>mon +.006-.009 above fixed hull, per-pixel heads below
- [x] Pool-tuned selection + entropy pixel budget (2026-11-15): sea>mon tattn +.02-.03 above fixed hull (UNet), MLP fixattn b<1 +.01-.02, linear at hull; entropy px >> random px; 4 sea tattn reruns (kn164) pending
- [ ] New levels 2026-11-15 (22 jobs): fix-bimon + tattn bimon>mon, mon>semi, semi>raw at b 0.25-3, sea>mon b3; redraw figures/tessera_frozen_simple.png
- [ ] PLANTEUR (tspl_*) + YieldSAT (tsyi_*) Tessera rounds 2026-11-15, 39 jobs each; fig figures/tessera_frozen_simple_all.png
- [ ] BioMassters Tessera round 2026-11-15 (17 jobs tsb_*): fix sea/bimon/mon, tattn sea>mon + bimon>mon b0.25-3; fig figures/tessera_frozen_simple_biomassters.png
- [ ] Stage B full fine-tuning (decide configs; task-trained attention + mixed-sequence training)
- [ ] Caches in $MANYUP_FEATURES/tessera KEPT for reuse (user 2026-11-15, ~380 GB)
