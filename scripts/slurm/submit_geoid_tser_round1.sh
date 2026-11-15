#!/bin/bash
# Temporal MiSTR round 1 (2026-11-04): cache the fetched series (after every fetch shard), fixed ps128 / 64 /
# 32 / 16 seeds 0,1, then warm 64c32 and 128c32 (entropy / random windows, q .0625 / .125 / .25,
# 2 reference passes; + all-previous references at q .125) and crop-free controls.
set -u
cd /scratch/timz/mAnyUp
FETCH=$(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^tser_fetch_/ {print $1}' | paste -sd: -)
CACHE=$(sbatch --parsable -J tser_cache --gres=none --cpus-per-task=4 --mem=32G --time=2:00:00 \
  ${FETCH:+--dependency=afterany:$FETCH} scripts/slurm/run.sh exp.geoidchange.tileseries_cache)
n=1
declare -A J
for PS in 128 64 32 16; do
  for S in 0 1; do
    J[$PS.$S]=$(sbatch --parsable --dependency=afterok:$CACHE -J ts_fix${PS}_s$S scripts/slurm/geoid_tser.sh fixed $PS $S)
    n=$((n + 1))
  done
done
for LR in 64 128; do
  for S in 0 1; do
    dep=--dependency=afterok:${J[$LR.$S]}
    sbatch --parsable $dep -J ts_fix${LR}_cont_s$S scripts/slurm/geoid_tser.sh cont $LR $S > /dev/null
    n=$((n + 1))
    for SEL in entropy random; do
      for Q in 0.0625 0.125 0.25; do
        sbatch --parsable $dep -J ts_${LR}c32_${SEL}_q${Q}_s$S scripts/slurm/geoid_tser.sh warm $LR 32 $S $SEL $Q 2 > /dev/null
        n=$((n + 1))
      done
    done
    sbatch --parsable $dep -J ts_${LR}c32_entropy_q0.125_r7_s$S scripts/slurm/geoid_tser.sh warm $LR 32 $S entropy 0.125 7 > /dev/null
    n=$((n + 1))
  done
done
echo "submitted $n (cache $CACHE)"
