# Appendix TODO

Decisions 2026-11-18 (user): settle the one-way warm-up pilot (cvprTODO) BEFORE launching items 1 + 4, so they run
under the final protocol; U-TAE / TSViT points stay in the appendix (not fig 03); item 5 download + inspection approved.

Work to do after the main-text deadline and before the appendix deadline. Check items off as they land; keep entries short.

## 1. One-way attention: trained accuracy vs GMACs under the round-1 protocol
Reviewer critique (2026-11-17): §3.3 says App. G "verifies empirically" that one-way attention saves compute while
keeping the needed context, but App. G Table 3 reports compute only, and Tables 4-5 are test-time masking probes on
one trained model. A core contribution with no direct accuracy evidence.

- [x] One-way warm-up pilot settled 2026-11-18: KEEP round 1 (joint oracle warm-up). PASTIS: one-way warm-up
      (OW and shared SH) loses 0.6-1.3 mIoU in 5/6 cells (seed std .03-.4); Bio ties. Items 1 + 4 run under round 1
- [ ] LAUNCHED 2026-11-18 (`logs/launch_attn_ablation.sh`, log `logs/launch_attn_ablation_2026-11-18.log`), PASTIS
      S16+S8 + S8+S4, q .125/.25/.5. Round-1 runs never saved their epoch-50 warm-up weights (stage 1 depends on q:
      oracle windows 8/16/32 S16+S8, 32/64/128 S8+S4), so:
  - S1 = stage-1-only oracle warm-up (`woracle50_ep50`, jobs `mxs1_*`), 6 configs x seeds 0/1/2 = 18 runs; the same
    checkpoints serve item 4 (App. B selectors, same pairs + budgets)
  - S2 = stage 2 from S1 (`train.init_from`, 50 ep, tag `_warm`), attention one_way / joint / fine_reads_coarse,
    seed 0 = 18 runs (`mxatt_*`); one_way rerun too so all three share the identical stage 1 (paired comparison)
  - smoke 2026-11-18 (kn122): joint + fine_reads_coarse train/test fine, peak 8 GB at S8+S4 q.5; smoke GMACs
    joint 57.9 > one_way 41.5 > fine_reads_coarse 25.1
- [ ] Table or small figure for App. G: test mIoU vs GMACs per variant, next to Table 3; check that §3.3
      "verifies empirically" and App. G "trades a little bit of performance" match the numbers
- [ ] If the gaps are small relative to seed noise, add seeds 1 + 2 of S2 (S2SEEDS="1 2" ARMS=S2; S1 exists)
- Reference, earlier protocol (2026-10-26, PASTIS, entropy + attention selector, 1 run each,
  `results/pastis/mixres.csv`, `model.attn` joint / cross_hr / cross): one-way = joint -0.8..+0.8 mIoU at
  25-38% fewer GMACs; cross-only loses 0.5-4.7 mIoU. Over 36 configs trained both ways: one-way -0.4 mIoU mean,
  median 27% fewer GMACs. Expect the same pattern; do not cite these numbers in the paper.

## 2. Seeds for the appendix results
Appendix results are single-seed (reviewer: "the entropy margin over grid is 0.7 mIoU with no error bars").
- [ ] Decide which tables/figures get seeds 1 + 2; first candidates, as the reviewer named them:
  - App. B where/when selector tables (`table/spatial-selector.tex`, `table/temporal-selector.tex`): random / grid /
    entropy (and attention / random / grid in time), S16+S8 and S8+S4, 6 budgets -> ~36 runs per extra seed
  - then the other one-seed appendix results (flexible temporal budget fig 20, TerraMind fig 15, ...) as time allows
- [ ] Report mean +- standard error (as fig 22), seed details stay in the appendix

## 3. Efficiency at scale (reviewer point 5; token counts done = App. A.3)
Reviewer: wall-clock win only for Base on PASTIS; Tiny latency on/near the seasonal curve; no peak memory, no per-sample
compute variance, no training cost. All appendix-only (extend `apx:throughput`), no training needed for (a)-(c).
- [ ] (a) Latency scaling over tile size (64 / 128 / 256 px) x Tiny / Base (no Large: user 2026-11-18), MiSTR vs
      fixed at matched GMACs; message = Tiny-on-64px is overhead-bound, the wall-clock win grows with tokens / model size.
  - LAUNCHED 2026-11-18: `exp.bench.mistr_throughput --tiles T` (TRAINED weights, k x k test samples mosaicked into
    one tile, threshold refit on mosaicked val so q holds; GMACs traced on the timed batches) over every PASTIS fixed +
    MiSTR seed-0 run of fig 21 (`logs/tpt_runs_pastis_{tiny,base}.txt`, 31 + 15), batch 32 / 8 / 2 at 64 / 128 / 256
    (equal pixels per batch), L40S, jobs `tpt_{tiny,base}_t{64,128,256}` -> `results/pastis/throughput_tile.csv`
  - smoke (bs8): 128 px Tiny S16+S8 q25 27 GMACs vs fixed S8Tsea 99 (64 px: 3.6 vs 10.4); crops scale ~ area
  - [ ] figure: latency vs GMACs per tile size; add the new Base H100 runs of (d) once they land
- [ ] (b) Peak memory: `peak_mem_gb` (incl. cached test data) + `peak_mem_run_gb` (above weights + data) in the same
      csv as (a); training peak in the logs ("peak mem ... GB")
- [ ] (c) Per-sample compute spread on test. LAUNCHED 2026-11-18: `exp.bench.mistr_crop_spread` over the 71 seed-0
      fig 03 MiSTR runs (jobs `cs_<task>`) -> `results/<task>/crop_spread.csv` (crop-count percentiles) +
      `crop_spread/<run>.pt` (per-sample counts); per-sample GMACs = crop-free pass + per-crop cost x crops (as
      `round1_main.mistr_cost`). Check: PASTIS S16+S8 q25 mean 48.61 = recorded 48.6; p5/p50/p95 = 0/42/117 crops
  - [ ] table: GMACs per sample mean + p5-p95 per config
- [ ] (d) train more MiSTR OlmoEarth-Base, at higher spatial resolution (e.g. S4season->S2month). This is not only to show the speed of MiSTR at higher resolution, but also to see if MiSTR can match SOTA performance on PASTIS. For this it is okay to start with fewer warmup epochs (say 10 instead of 50) to save computation.
  - LAUNCHED 2026-11-18 on H100 (`main_result.sh` GRES=gpu:h100:1, log `logs/launch_base_h100_2026-11-18.log`), seed 0:
    MiSTR S8+S4 / S6+S3 / S4+S2 x q 1/8, 1/4, batch 16, warm-up 10 ep (`woracle10`; 6 chains); q50 reruns of
    S12+S6 / S10+S5 (OOM'd on L40S; batch 32, warm-up 50, resume); fixed S6Tmon + S4Tsea (batch 16), S6Tsea (32)
  - caveat: batch 16 + warm-up 10 differ from the other Base points (batch 32, warm-up 50); state it
  - smoke (L40S, bs4): S4+S2 q25 stage 2 peak 12.5 GB (~3 GB/sample) -> batch 32 would not fit 80 GB
  - SOTA check: our mIoU = 64 px tiles of fold 5; published PASTIS numbers use the official protocol -> match first

## 4. Internally consistent appendix tables (reviewer point 6)
Reviewer: Table 1 (App. B) "no HR" S8Tsea = 52.3 but Table 7 fixed S8Tsea = 53.0 -- a cross-protocol gap larger than
some claimed margins. Cause: App. B tables come from the earlier, shorter protocol (1 seed); Table 7 / fig 03 = round 1
(3 seeds). Every appendix table must use one protocol, or say so in its caption, before the appendix is submitted.
- [ ] Rerun App. B under the round-1 protocol (= main text), PASTIS, 3 seeds (covers item 2 for these tables):
  - Table 1 (where, `table/spatial-selector.tex`): random / grid / entropy, S16+S8 n 8/16/32 + S8+S4 n 32/64/128
    (~18 runs/seed); "no HR" row = fig 03 fixed S16Tsea / S8Tsea (reuse, no new runs)
  - Table 2 (when, `table/temporal-selector.tex`): attention / random / grid / entropy in time (~8 runs/seed)
- LAUNCHED 2026-11-18 (user OK): tables now hold the other axis at the METHOD's choice (Table 1: where
  random/grid at when=attention, q 1/8 1/4 1/2; Table 2: when random/entropy/grid at where=uncertainty, q 1/4
  only; new `select.when=grid` = seasons cycling over the window lattice). Method row = fig 03 MiSTR, "no HR"
  = fig 03 fixed (3 seeds, reused). Shared stage 1: 18 stage-1-only runs (oracle warm-up, 50 ep) -> 60 stage-2
  runs init_from them (36 where + 18 when + 6 seed-0 method checks vs fig 03). 87 sbatch, ~55 GPU-h; configs
  `exp.mistr.selector_tables_configs`, launcher `scripts/slurm/selector_tables.sh`, jobs `sbs1_*`/`sbs2_*`, log
  `logs/launch_selector_tables_2026-11-18.log`. Next: check the 6 method checks vs fig 03, then the tables
  (test + val, mean +- s.e., realized GMACs); captions change (other axis = the method's choice)
- [ ] Audit every other appendix table / figure for its protocol and seeds; rerun or caption it:
      fig 10 temporal ablation (legacy, half epochs: caption says so), fig 20 flexible time budget, one-way tables
      (Tables 3-5), selection samples, throughput; TerraMind / Tessera = own models (state)
- [ ] Reviewer's test-tuning charge: report val alongside test for the selector tables (rankings must hold on val),
      and state in App. B that design choices are made on val

## 5. DailyWildfireCAN: GEOID-Flood-style MiSTR on next-day wildfire spread (arXiv:2611.14207, added 2026-11-18)
A second many-inputs, many-outputs change task next to §5 flood tracking. Fire spread is local in space and time,
which is the case where MiSTR's GEOID gain was largest.
- Dataset facts (paper v1, 10 Nov 2026): 2,440 Canadian fires 2017-24, 33 features on a 90 m grid, 256x256 px tiles
  (23 km). Inputs: S2 L2A 6 bands (B02/03/04/08/11/12), ERA5-Land weather (6), ASTER DEM (3), VIIRS NDVI/EVI, SCANFI
  forest structure (13), land cover, CanLaD, human influence. Label = newly burned pixels t -> t+1 (CFSDS: NBAC +
  MODIS/VIIRS active fire). Multi-temporal split: 3-day window, 36.7k train / 3.1k val / test Easy 13.2k, Medium
  11.2k, Hard 1.2k (held-out clusters + 2024). Metric AUC-PR (+ P/R at 0.5, tolerance F1). Best published:
  U-TAE .352/.306/.259, ConvLSTM .340/.278/.222; OlmoEarth mono-temporal .277/.221/.183. CC BY-NC-SA 4.0.
  Data: huggingface.co/datasets/DailyWildfireCAN/DailyWildfireCAN, code github.com/hagerradi/DailyWildFireCAN.
- [x] Inspection set downloaded 2026-11-18 -> `data/DailyWildfireCAN/` (metadata JSONs, split IDs, train stats,
      representative sample, multi-temporal test_hard.tar 5.9 GB, 20 median-size raw fires 0.7 GB). Full sizes:
      raw per-fire h5 162 GB (2,440 files, median 36 MB, max 2.4 GB); packed mono 151 GB, packed 3-day 364 GB (static
      layers repeated per day). /scratch has 450 GB free, /project 227 GB: if needed, pull raw_data/fire_data only
      (162 GB) and build our own windows; never the packed 3-day set. Download runs ~100 MB/s from the login node.
  Findings (20 raw fires / 44 tile series; 300 test-hard 3-day samples):
  - S2 is stored ONLY at 90 m (256x256, nearest-resampled, 6 bands), no 10 m imagery. OE sees 9x coarser S2 than
    in pretraining and half its bands; fine tokens can only add 90 m detail, not finer
  - days per tile series: median 6.5, p90 22, max 36; 45% have >= 8 days, 25% >= 16 -> T = 8 causal windows are
    feasible for about half the fires, T = 16 for a quarter
  - S2 is nearly static in time: median 2 distinct acquisitions per series (max 7); in the 3-day samples 85% use the
    same image at all 3 steps, only 10% fresh on day T, median age 7 d. What changes daily is the fire state
    (cumulative mask, arrival time) + ERA5 weather (9 km, smooth). So MiSTR's time axis here is about the fire mask,
    not imagery: the GEOID argument (fine tokens where/when the image changes) maps to "fine tokens at the fire front"
  - target is very sparse: 0.24% positive pixels mean, 0.01% median, 45% of samples have an empty target; day-T
    burned share 5.5%. A fire-front (dilated perimeter) selector is a strong cheap prior; an entropy selector must
    beat it
  - the paper's OE baseline = OlmoEarth-v1.2-Base on all 50 channels; how the non-S2 channels enter OE is not in the
    main text (check their App. B / code before designing ours)
  - labels per tile series (metadata JSONs, all fires; every fire day is labelled): train 3,122 series, median 12
    label days (p90 45), longest consecutive run median 9, >= 8 days 56%, >= 16 days 32%; val 213 / test-easy 744
    series similar; test medium/hard IDs are not in the split JSON
  - realism: `burned so far` / arrival time / `observed_coords` are CFSDS interpolated day-of-burn (inside the final,
    post-fire NBAC perimeter), not raw detections (76 px observed on days 4-5, assigned to day 6). Real-time input =
    raw FIRMS VIIRS 375 m / MODIS hotspots up to day T (needs a FIRMS MAP_KEY). ERA5-Land day T = proxy (real time:
    ~5 d latency; a real system uses a T+1 forecast). S2 / VIIRS NDVI / static layers are fine
  - user idea 2026-11-18: ViT from scratch (no OE); static encoded once, S2 encoded on arrival, MiSTR on the daily
    stream; spatial + temporal selection even if flexible resolution does not pay
- [x] 2026-11-18: raw h5 (162 GB) in /project/6101782/timz/DailyWildfireCAN; exp/wildfire/data.py rebuild == released
      test_hard to float16 (300 samples, labels exact), all 5 split counts == README, test medium/hard IDs recovered
      (exp/wildfire/verify.py); store (exp/wildfire/store.py, 55 GB scratch cache, 63 ms/sample, == rebuild)
- [ ] Go / no-go RUNNING (launched 2026-11-18, scripts/slurm/wildfire_fixed.sh -> results/wildfire/vit.csv): FireViT
      192x12 from scratch, authors' recipe, patch 16 / 8 / 4 at lr 1e-3 + patch 16 / 8 at 3e-4, seed 0
  - 2026-11-18 evening: ViTs at val AUC-PR .05-.10 (p16/p8, epoch 15/20) = BELOW the dilation heuristic (our metric:
    k3 val .142 / easy .178 / hard .166, paper k3? .164 / .144; k5 .211 / .248 / .231). p4 lr1e-3 stuck at loss .50
    -> chain cancelled (resumable). Fix before any comparison: burned-mask residual into the head or a conv decoder
  - user idea 2026-11-18: fetch S2 L2A + S1 RTC (Planetary Computer, as GEOID) on the tiles' EPSG:3347 grid at 30 m;
    label = CFSDS burn day -> "burned between acquisitions" (detection, GEOID-style tracking) + next-day / 3-day
    forecast on their samples with the fetched imagery. Proposed: 20 tile-year pilot first (counts, usable share,
    size); full fetch ~0.5-1 TB at 30 m -> needs aip-evanesce or cropping
  - user 2026-11-18: 8 dates per location, keep 10 m. Fire footprint per tile-year (store): bbox side median 10.9 km
    (p90 23 = full tile), burn span first->last day median 19 d (p75 37, p90 63); crop to bbox + 1 km = 45% of tile area
  - S1/S2 pilot RUNNING (job 7767550, exp/wildfire/fetch_s12.py, 20 tile-years: 10 train / 5 test_hard / 5 test_easy,
    -> data/DailyWildfireCAN-S12-pilot on scratch): S2 L2A 8 dates (2 pre-fire + spread over the burn, SCL clear share),
    10 m bands at 10 m + 20 m bands/SCL at 20 m, S1 RTC same orbit up to 8 passes, burn-day map (90 m) per pixel
  - storage: 2026-11-18 deleted non-PASTIS Tessera caches (biomassters/planteur/yieldsat, ~1.47 TB, user OK); PASTIS Tessera caches (933 GB) kept
- [ ] Go / no-go: the static S2 and the 90 m grid weaken both MiSTR arguments (temporal + spatial). Before building,
      run a fixed-resolution check on the 3-day protocol: is fixed S4 (or S8) better than S16 at all? If not, there
      is no headroom for mixed resolution and the item should be dropped
- [ ] Download + inspect (rest): size, format, how many days per event (we need windows longer than 3 days for MiSTR to
      have temporal headroom: build T = 8/16 causal windows from the continuous events, keep their 3-day window as
      the comparable protocol), S2 cloud/nodata per day (S2 revisits every ~5 days, so most days have no new S2)
- [ ] Open design questions before any code:
  - OlmoEarth input: S2 at 90 m is 9x coarser than OE's 10 m pretraining; the other 27 features are not OE
    modalities (check which OE has: SRTM / WorldCover / ERA5?), so they need a new per-patch embedding or late fusion
  - patch pair at 256 px: S16 coarse = 256 tokens/step; fine S8 / S4 (GEOID used 64c32 / 64c16 at 512 px)
  - selector: GEOID's joint pair-entropy selector + budget-range training (one model per pair); fire-front prior
    (current burn mask dilation) is a cheap baseline selector to beat
- [ ] Protocol = GEOID tracking (tiletrack.py): causal attention, cost up to the predicted day, spatial-only mixing;
      report AUC-PR on all three test splits vs fixed S16 / S8 and the paper's U-TAE + OE numbers, GMACs on each

## 6. Non-ViT / SITS-specific baselines: U-TAE and TSViT on the four main datasets (added 2026-11-18)
Reviewers will ask how MiSTR compares to the standard SITS models, not only to OlmoEarth variants.
- State now: generic U-TAE trainer exists (`exp/utae/train.py`, commit b7fb0d3, `Task.utae` set for PASTIS,
  PLANTEUR, BioMassters, YieldSAT); the 2026-09-24 runs (pastis / bio / geo, 3 lr) were cancelled after 2-5 epochs, so
  no generic U-TAE result exists. Old official-loader PASTIS U-TAE (128 px, all dates, 32 ep): S2 61.2 mIoU, S2+S1A
  early 62.3 (`results/pastis/utae_pastis.csv`; not comparable: different tiling + protocol). TSViT is not in the
  repo: port the official DeepSatModels TSViT into third_party (check its license).
- [ ] U-TAE: lr sweep {1e-3, 3e-4} on val, 100 ep (Bio 20), seed 0, then 3 seeds at the best lr; same 64 px tiles,
      splits and metrics as fig 03; inputs = every raw acquisition (its native design) -> state this in the caption
- [ ] TSViT: same tiles; its PASTIS setup is 24 px crops at patch 2, so at 64 px pick a patch size (4?) that fits
      memory, and report it; monthly-composite inputs (it needs a fixed T) on all four datasets
- [ ] GMACs per SITS with the same counter as fig 03 (results tables show compute): a point per model on the fig 03
      axes, or an appendix table (score, GMACs, params) per dataset
- [ ] Expect U-TAE to be strong and cheap on PASTIS (1.1 M params); the message is the accuracy-compute position,
      not a win on every dataset. DECIDED: appendix table/figure only, not fig 03
