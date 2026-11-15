#!/bin/bash
# Round 3 of GEOID 512 px tile pairs (2026-11-04): coarse patch sizes between ps64 and ps128 that do
# not divide the tile (ps80 / ps96 / ps112 -> 7x7 / 6x6 / 5x5 tokens on the tile replicate-padded,
# centred, to 560 / 576 / 560 px; MixSeq crops the map back). Fixed seeds 0-3, then warm 32 px crops
# (entropy, random, + no-crop control), each waiting on its fixed checkpoint.
set -u
cd /scratch/timz/mAnyUp
declare -A J
for T in flood water; do
  for PS in 80 96 112; do
    for S in 0 1 2 3; do
      J[$T.$PS.$S]=$(sbatch --parsable -J tp_${T}_fix${PS}_s$S scripts/slurm/geoid_tile.sh fixed $PS $T $S)
    done
  done
done
n=${#J[@]}
for T in flood water; do
  for PS in 80 96 112; do
    for S in 0 1 2 3; do
      dep=--dependency=afterok:${J[$T.$PS.$S]}
      sbatch --parsable $dep -J tp_${T}_${PS}c32_ent_s$S scripts/slurm/geoid_tile.sh warm $PS 32 $T $S ent cont > /dev/null
      sbatch --parsable $dep -J tp_${T}_${PS}c32_rand_s$S scripts/slurm/geoid_tile.sh warm $PS 32 $T $S rand > /dev/null
      n=$((n + 2))
    done
  done
done
echo "submitted $n"
