#!/bin/bash
# Monthly + CutMix tracking, round 1 (2026-11-08), CLUSTER part. Seed 0 main arms run on the interactive GPU
# (logs/trkM_round1_local.sh). Here: seed 1 fixed ps128/64/32 -> warm 128c64 / 64c32 / 128c32 (joint), and seed-0
# ablations of fixed ps64: no CutMix (mix_p 0) and non-causal attention.
set -u
cd /scratch/timz/mAnyUp
L=scripts/slurm/geoid_trackM.sh
declare -A J
n=0
for PS in 128 64 32; do
  J[$PS]=$(sbatch --parsable -J trkM_fix${PS}_s1 $L fixed $PS 1); n=$((n + 1))
done
sbatch --parsable --dependency=afterok:${J[128]} -J trkM_128c64_tjoint_s1 $L warm 128 64 1 joint > /dev/null
sbatch --parsable --dependency=afterok:${J[128]} -J trkM_128c32_tjoint_s1 $L warm 128 32 1 joint > /dev/null
sbatch --parsable --dependency=afterok:${J[64]} -J trkM_64c32_tjoint_s1 $L warm 64 32 1 joint > /dev/null
n=$((n + 3))
sbatch --parsable -J trkM_fix64_nomix_s0 $L fixed 64 0 _nomix mix_p=0 > /dev/null
sbatch --parsable -J trkM_fix64_nc_s0 $L fixed 64 0 _nc causal=0 > /dev/null
n=$((n + 2))
echo "submitted $n"
