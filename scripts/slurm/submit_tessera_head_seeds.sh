#!/bin/bash
# Fig 17's plotted configs (exp.viz.tessera_frozen_tradeoff.paper: fixed composites + task-tuned
# attention MiSTR, 5 pairs x 6 budgets), UNet head seeds 1 2, one job per config.
#   [DRY=1] bash scripts/slurm/submit_tessera_head_seeds.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
CFGS="fix-sea fix-bimon fix-mon fix-semi fix-raw"
for p in "sea>mon" "bimon>mon" "mon>semi" "mon>raw" "semi>raw"; do
  for b in 0.25 0.5 1 1.5 2 3; do CFGS+=" $p-b$b-tattn"; done
done
n=0
for c in $CFGS; do
  j="tsseed_$(echo "$c" | tr '>.' 'T_')"
  if [ -n "${DRY:-}" ]; then echo "sbatch -J $j scripts/slurm/tessera_head_seeds.sh $c"; else sbatch -J "$j" scripts/slurm/tessera_head_seeds.sh "$c"; fi
  n=$((n + 1))
done
echo "$n jobs"
