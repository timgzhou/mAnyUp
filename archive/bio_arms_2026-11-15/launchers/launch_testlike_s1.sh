#!/bin/bash
# Test-like stage 1 + C at 20 epochs (2026-11-15, user). q.25, seed 0, S16+S8 (16c8) + S12+S6 (12c12p6).
#   S1T   OlmoEarth + warm-up = the run's own selector with where = label oracle (q.25), when =
#         attention (one season), one-way attention, + coarse / fine losses (both stages);
#         BioMassters 10 + 10 ep (vs round-1 A), PASTIS 50 + 50 (its round-1 protocol)
#   CL    BioMassters: init backbone of fixed S<f>Tmon (20 ep) + head of S<c>Tsea (20 ep),
#         20 ep, + coarse / fine losses (vs the bio_sim B-20 runs, round1_main --bio_init)
#   C     the same without the losses
#   NS1   control: no stage 1 (selector from epoch 1), OlmoEarth, + losses; Bio both pairs, PASTIS S12+S6
#   FZB   pilot (2026-11-15, user): train.freeze_blocks (blocks' attn + MLP frozen; embedders, norms,
#         head train), 20 ep, Bio: fixed S12Tsea + S6Tmon, MiSTR S12+S6 S1T -- speed + accuracy vs full FT
#   TL2   (2026-11-15, user): train.tune_last=2 (last 2 blocks + final norm train), 20 ep, Bio:
#         fixed S16-S6 Tsea + S8/S6 Tmon, MiSTR S16+S8 / S12+S6 S1T (+ losses)
#   [ARMS="S1T CL C NS1 FZB"] [DRY=1] bash logs/launch_testlike_s1.sh
cd /scratch/timz/mAnyUp
declare -A LR=([16]=fixed_biomassters_S16Tsea_ep20_seed0_6c573848 [12]=fixed_biomassters_S12Tsea_ep20_seed0_1ec4c40f)
declare -A HR=([16]=fixed_biomassters_S8Tmon_ep20_seed0_5ba1844e [12]=fixed_biomassters_S6Tmon_ep20_seed0_f90a970b)
declare -A PAIR=([16]=16c8 [12]=12c12p6)
LOSS="train.coarse_loss=1 train.fine_loss=1"
for arm in ${ARMS:-S1T CL C}; do
  case $arm in
    S1T) TASKS="pastis biomassters" PAIRS="16c8 12c12p6" QS=0.25 \
           OVERRIDE="train.warmup=select train.warmup_windows=0 train.warmup_attention=one_way $LOSS" \
           bash scripts/slurm/main_result.sh ;;
    NS1) # control: no stage 1, the selector from epoch 1, from OlmoEarth, + losses (user 2026-11-15)
         X="train.warmup=none train.warmup_epochs=0 train.warmup_windows=0 $LOSS"
         TASKS=biomassters PAIRS="16c8 12c12p6" QS=0.25 OVERRIDE="$X" bash scripts/slurm/main_result.sh
         TASKS=pastis PAIRS=12c12p6 QS=0.25 OVERRIDE="$X" bash scripts/slurm/main_result.sh ;;
    FZB) FZ="train.freeze_blocks=1"
         KIND=fixed TASKS=biomassters PATCHES=12 FAMS=sea OVERRIDE="$FZ" bash scripts/slurm/main_result.sh
         KIND=fixed TASKS=biomassters PATCHES=6 FAMS=mon OVERRIDE="$FZ" bash scripts/slurm/main_result.sh
         TASKS=biomassters PAIRS=12c12p6 QS=0.25 \
           OVERRIDE="train.warmup=select train.warmup_windows=0 train.warmup_attention=one_way $LOSS $FZ" \
           bash scripts/slurm/main_result.sh ;;
    TL2) T="train.tune_last=2"
         KIND=fixed TASKS=biomassters PATCHES="16 14 12 10 8 6" FAMS=sea OVERRIDE="$T" bash scripts/slurm/main_result.sh
         KIND=fixed TASKS=biomassters PATCHES="8 6" FAMS=mon OVERRIDE="$T" bash scripts/slurm/main_result.sh
         TASKS=biomassters PAIRS="16c8 12c12p6" QS=0.25 \
           OVERRIDE="train.warmup=select train.warmup_windows=0 train.warmup_attention=one_way $LOSS $T" \
           bash scripts/slurm/main_result.sh ;;
    CL|C) for c in 16 12; do
            X="train.epochs=20 train.warmup=none train.warmup_epochs=0 train.warmup_windows=0"
            X="$X train.init_from=${LR[$c]} train.init_mix=${HR[$c]} train.init_mix_weight=1"
            [ $arm = CL ] && X="$X $LOSS"
            TASKS=biomassters PAIRS="${PAIR[$c]}" QS=0.25 OVERRIDE="$X" bash scripts/slurm/main_result.sh
          done ;;
  esac
done
