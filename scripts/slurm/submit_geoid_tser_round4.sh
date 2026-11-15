#!/bin/bash
# Temporal MiSTR round 4 (2026-11-05): pass spacing. Windows of T=6 passes, either all passes (GAP=0, mostly 6-d
# revisit) or thinned to passes >= 10 d apart around the post (GAP=10, ~12-d spacing, adjacent passes less likely
# to show the same flood). Same 1381 test crops in both. en setup (early ref + no target at post +-1), tscore max.
# Fixed ps128/64/32 then warm 128c32 q .125 and 64c32 q .25, entropy / random, seeds 0,1.
set -u
cd /scratch/timz/mAnyUp
L=scripts/slurm/geoid_tser2.sh
n=0
for GP in 0 10; do
  for S in 0 1; do
    declare -A J=()
    for PS in 128 64 32; do
      J[$PS]=$(T=6 GAP=$GP sbatch --parsable --export=ALL -J ts2en_T6g${GP}_fix${PS}_s$S $L fixed en $PS $S)
      n=$((n + 1))
    done
    for SEL in entropy random; do
      T=6 GAP=$GP sbatch --parsable --export=ALL --dependency=afterok:${J[128]} \
        -J ts2en_T6g${GP}_128c32_${SEL}_s$S $L warm en 128 32 $S $SEL 0.125 near > /dev/null
      T=6 GAP=$GP sbatch --parsable --export=ALL --dependency=afterok:${J[64]} \
        -J ts2en_T6g${GP}_64c32_${SEL}_s$S $L warm en 64 32 $S $SEL 0.25 near > /dev/null
      n=$((n + 2))
    done
  done
done
echo "submitted $n"
