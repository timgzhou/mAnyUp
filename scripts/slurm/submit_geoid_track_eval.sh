#!/bin/bash
# Flood tracking: eval-only rescore of round-1 checkpoints with labelled-date mIoU + the wet-side selector,
# budgets q .125-1 for every crop model (2026-11-07).
set -u
cd /scratch/timz/mAnyUp
L=scripts/slurm/geoid_track.sh
sbatch --parsable -J trkev_fixed $L evalfixed > /dev/null
n=1
for S in 0 1; do
  for LR in 128 64; do
    for Q in 0.25 0.5; do
      sbatch --parsable -J trkev_${LR}c32_q${Q}_tjoint_s$S $L evalck trk_${LR}c32_q${Q}_tjoint $LR 32 $S $Q joint > /dev/null
      n=$((n + 1))
    done
  done
  for TS in random spatial; do
    sbatch --parsable -J trkev_64c32_q0.25_t${TS}_s$S $L evalck trk_64c32_q0.25_t$TS 64 32 $S 0.25 $TS > /dev/null
    n=$((n + 1))
  done
done
echo "submitted $n"
