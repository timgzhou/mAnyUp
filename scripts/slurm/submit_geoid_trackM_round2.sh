#!/bin/bash
# Monthly + CutMix tracking, round 2 (2026-11-08): the seed-0 runs that died on the interactive GPU, now on the
# cluster (fixed ps128/64/32 -> 128c64 / 128c32 / 64c32 joint, 64c32 spatial / random), and the crop-free
# continuation control (fixed + 8 ep) for both seeds.
set -u
cd /scratch/timz/mAnyUp
L=scripts/slurm/geoid_trackM.sh
declare -A J
n=0
for PS in 128 64 32; do
  J[$PS]=$(sbatch --parsable -J trkM_fix${PS}_s0 $L fixed $PS 0); n=$((n + 1))
  sbatch --parsable --dependency=afterok:${J[$PS]} -J trkM_fix${PS}_cont_s0 $L cont $PS 0 > /dev/null
  sbatch --parsable -J trkM_fix${PS}_cont_s1 $L cont $PS 1 > /dev/null
  n=$((n + 2))
done
for A in "128 64 joint" "128 32 joint" "64 32 joint" "64 32 spatial" "64 32 random"; do
  set -- $A
  sbatch --parsable --dependency=afterok:${J[$1]} -J trkM_${1}c${2}_t${3}_s0 $L warm $1 $2 0 $3 > /dev/null
  n=$((n + 1))
done
echo "submitted $n"
