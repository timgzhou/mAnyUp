#!/bin/bash
# Round 2 of GEOID 512 px tile pairs (2026-11-04): seeds 2,3 for fixed ps16/32/64 + 64c16;
# fixed ps128 seeds 0-3; new combos 64c32, 128c64, 128c32 seeds 0-3. Warm jobs wait on their fixed ckpt.
set -u
cd /scratch/timz/mAnyUp
declare -A J
for T in flood water; do
  for PS in 16 32 64; do
    for S in 2 3; do
      J[$T.$PS.$S]=$(sbatch --parsable -J tp_${T}_fix${PS}_s$S scripts/slurm/geoid_tile.sh fixed $PS $T $S)
    done
  done
  for S in 0 1 2 3; do
    J[$T.128.$S]=$(sbatch --parsable -J tp_${T}_fix128_s$S scripts/slurm/geoid_tile.sh fixed 128 $T $S)
  done
done
n=${#J[@]}
sub() {  # LR CROP TARGET SEED ARMS...
  local LR=$1 CP=$2 T=$3 S=$4
  shift 4
  local dep=()
  if [ -n "${J[$T.$LR.$S]:-}" ]; then dep=(--dependency=afterok:${J[$T.$LR.$S]}); fi
  sbatch --parsable "${dep[@]}" -J tp_${T}_${LR}c${CP}_$1_s$S scripts/slurm/geoid_tile.sh warm $LR $CP $T $S "$@" > /dev/null
  n=$((n + 1))
}
for T in flood water; do
  for S in 2 3; do
    sub 64 16 $T $S ent cont
    sub 64 16 $T $S rand
  done
  for S in 0 1 2 3; do
    sub 64 32 $T $S ent
    sub 64 32 $T $S rand
    sub 128 64 $T $S ent cont
    sub 128 64 $T $S rand
    sub 128 32 $T $S ent
    sub 128 32 $T $S rand
  done
done
echo "submitted $n"
