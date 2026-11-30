#!/bin/bash
# PASTIS SOTA add-on: continue the best Base MiSTR (S4+S2 t32 q25, 66.32) with each decoder,
# as chains of <= 3 h links (train.py resumes per epoch; a finished run exits at once).
#   bash exp/pastis_sota/launch.sh [decoder ...]     (default: none conv query)
cd "$(dirname "$0")/../.."
EXC=$(grep -o "^EXC=[^ ]*" scripts/slurm/main_result.sh | cut -d= -f2)
INIT=mistr_pastis_S4Tmon+S2Tmon-w4_q25_when-a2d2_base_t32_ep100_seed0_a8e55fd5
LINKS=${LINKS:-4}
GRES=${GRES:-gpu:l40s:1}   # H100 at bs 8 (58 GB); L40S (48 GB) at bs 4
BS=${BS:-4}
for d in "${@:-none conv query}"; do
  for d1 in $d; do
    dep=""
    for l in $(seq 1 $LINKS); do
      j=$(EMAIL= sbatch --parsable -J sota_${d1}_$l --time=3:00:00 --gres=$GRES --mem=128G \
          --exclude=$EXC ${dep:+--dependency=afterany:$dep} \
          scripts/slurm/run.sh exp.pastis_sota.train --init $INIT --decoder $d1 --epochs 30 --batch_size $BS)
      echo "$d1 link $l $j"; dep=$j
    done
  done
done
