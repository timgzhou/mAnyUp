#!/bin/bash
# Flood tracking round 1 (2026-11-06): causal fixed ps128/64/32 (+ non-causal ps64 = leak control), then warm
# 128c32 / 64c32 at q .25 / .5 trained with the joint selector, + 64c32 q .25 trained with random / spatial-only
# selection. Seeds 0, 1. Every warm run is evaluated with all four selectors.
set -u
cd /scratch/timz/mAnyUp
L=scripts/slurm/geoid_track.sh
n=0
for S in 0 1; do
  declare -A J=()
  for PS in 128 64 32; do
    J[$PS]=$(sbatch --parsable -J trk_fix${PS}_s$S $L fixed $PS $S); n=$((n + 1))
  done
  sbatch --parsable -J trk_fix64_nc_s$S $L fixed 64 $S 0 > /dev/null; n=$((n + 1))
  for LR in 128 64; do
    for Q in 0.25 0.5; do
      sbatch --parsable --dependency=afterok:${J[$LR]} -J trk_${LR}c32_q${Q}_tjoint_s$S $L warm $LR 32 $S $Q joint > /dev/null
      n=$((n + 1))
    done
  done
  for TS in random spatial; do
    sbatch --parsable --dependency=afterok:${J[64]} -J trk_64c32_q0.25_t${TS}_s$S $L warm 64 32 $S 0.25 $TS > /dev/null
    n=$((n + 1))
  done
done
echo "submitted $n"
