#!/bin/bash
# LATE EVENT POSITIONS (App. K, 2026-11-20): fetch long3 test series -> cache -> re-score every round-O checkpoint
# with the labelled date at timestep 24 (overlap check vs long2), 28 and 31 -> results/geoidchange/trackN_rescore_late.jsonl
# + prefix GMACs. Run from the repo root (login node): bash scripts/slurm/geoid_late_events.sh
set -euo pipefail
NS=16
ids=()
for S in $(seq 0 $((NS - 1))); do
  ids+=($(sbatch --parsable -J tsl3_fetch_s$S scripts/slurm/geoid_tser_long3_fetch.sh $S $NS))
done
dep=$(IFS=:; echo "${ids[*]}")
cache=$(sbatch --parsable -J tsl3_cache --dependency=afterany:$dep scripts/slurm/geoid_tser_long3_cache.sh)
echo "fetch ${ids[*]} -> cache $cache"
sbatch -J tsl3_flops --dependency=afterok:$cache scripts/slurm/geoid_tser_long3_flops.sh
COMMON="root=data/GEOID-Flood-tileseries-long3/cache ks=24,28,31 out=results/geoidchange/trackN_rescore_late.jsonl fast_prep=1"
EX=--exclude=kn001,kn007,kn016,kn018,kn101,kn117,kn153,kn159,kn164
for c in 128c64 128c32 64c32 64c16; do
  L=${c%c*}; C=${c#*c}
  sbatch $EX -J late_trkO_${c}_qr --dependency=afterok:$cache scripts/slurm/geoid_trackN_rescore.sh \
    trkO_${c}_qr $L $C trunc=1 q_unit=series qs=0.01,0.02,0.03,0.04,0.06,0.08 $COMMON
done
for L in 32 64 128; do
  for v in "" _cont; do
    for s in 0 1 2; do
      [ -f checkpoints/geoidchange/trkO_fix${L}${v}_s$s.pt ] || continue
      sbatch $EX -J late_trkO_fix${L}${v}_s$s --dependency=afterok:$cache scripts/slurm/geoid_trackN_rescore.sh \
        trkO_fix${L}${v} $L 0 seed=$s qs=0 $COMMON
    done
  done
done
