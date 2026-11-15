#!/bin/bash
# Temporal MiSTR round 2 (2026-11-04): early-flood fixes. Fixed ps128/64/32 with early reference + no target at
# post +-1 (en), ablations at ps64 (n: near only, e: early ref only); warm 128c32 entropy/random q .125/.25 and
# 64c32 q .25 with crops also learnt at near picks, + 128c32 entropy q .25 crops at post only, + 128 control.
set -u
cd /scratch/timz/mAnyUp
L=scripts/slurm/geoid_tser2.sh
declare -A J
n=0
for S in 0 1; do
  for PS in 128 64 32; do
    J[$PS.$S]=$(sbatch --parsable -J ts2en_fix${PS}_s$S $L fixed en $PS $S); n=$((n + 1))
  done
  for TAG in n e; do
    sbatch --parsable -J ts2${TAG}_fix64_s$S $L fixed $TAG 64 $S > /dev/null; n=$((n + 1))
  done
done
for S in 0 1; do
  d128=--dependency=afterok:${J[128.$S]}
  d64=--dependency=afterok:${J[64.$S]}
  for SEL in entropy random; do
    for Q in 0.125 0.25; do
      sbatch --parsable $d128 -J ts2en_128c32_${SEL}_q${Q}_s$S $L warm en 128 32 $S $SEL $Q near > /dev/null; n=$((n + 1))
    done
    sbatch --parsable $d64 -J ts2en_64c32_${SEL}_q0.25_s$S $L warm en 64 32 $S $SEL 0.25 near > /dev/null; n=$((n + 1))
  done
  sbatch --parsable $d128 -J ts2en_128c32_entropy_q0.25_toracle_s$S $L warm en 128 32 $S entropy 0.25 oracle > /dev/null
  sbatch --parsable $d128 -J ts2en_fix128_cont_s$S $L cont en 128 $S > /dev/null
  n=$((n + 2))
done
echo "submitted $n"
