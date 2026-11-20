#!/bin/bash
# BioMassters round "init60" (2026-11-14, user): MiSTR initialized from the 60-epoch fixed S{c}Tsea
# (round-1 20 ep + two +20 continuations, near flat) and trained 40 epochs with the existing
# schedule (plateau, lr 1e-3, no oracle stage). Control: each seasonal base continued 40 epochs.
# S6+S3 gets expandable_segments (its q.5 run OOMed on fragmentation every ~5 epochs on L40S).
cd /scratch/timz/mAnyUp
declare -A SEA=([16]=fixed_biomassters_S16Tsea_warm_ep20_seed0_4cf1f65c [14]=fixed_biomassters_S14Tsea_warm_ep20_seed0_3f6ccdb6
                [12]=fixed_biomassters_S12Tsea_warm_ep20_seed0_5d787c1a [10]=fixed_biomassters_S10Tsea_warm_ep20_seed0_25e44964
                [8]=fixed_biomassters_S8Tsea_warm_ep20_seed0_3c088a9e [6]=fixed_biomassters_S6Tsea_warm_ep20_seed0_79582898)
WARM="train.epochs=40 train.warmup=none train.warmup_epochs=0 train.warmup_windows=0"
for pair in 16c8 14c14p7 12c12p6 10c10p5 8c4 6c6p3; do
  c=${pair%%c*}
  ( [ $c = 6 ] && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TASKS=biomassters PAIRS="$pair" OVERRIDE="$WARM train.init_from=${SEA[$c]}" \
      HOURS_SCALE="biomassters=0.9" bash scripts/slurm/main_result.sh )
done
for ps in 16 14 12 10 8 6; do
  KIND=fixed TASKS=biomassters PATCHES=$ps FAMS=sea OVERRIDE="train.epochs=40 train.init_from=${SEA[$ps]}" \
    HOURS_SCALE="biomassters=0.5" bash scripts/slurm/main_result.sh
done
