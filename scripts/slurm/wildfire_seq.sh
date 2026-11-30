#!/bin/bash
# DailyWildfireCAN full-history, time-causal FireViT (exp.wildfire.seq): every prediction sees the
# tile's earlier fire days (<= K), causal attention in time, a next-day prediction after every day;
# scored on the authors' 3-day samples (same targets / AUC-PR). K=3 = same code, 3-day history control.
# Chains of <= 3 h links (resumable). Results: results/wildfire/seq.csv.
#   [RUNS="16:mask:16 16:mask:3"] [LINKS=3] [BS=4] [DRY=1] bash scripts/slurm/wildfire_seq.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EMAIL=
EXC=kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131,kn164,kn016
RUNS=${RUNS:-"16:mask:16 16:mask:3"}; LINKS=${LINKS:-3}; BS=${BS:-4}
# MINH=3 LOSS=step (2026-11-21 recipe fix): supervise only steps with >= 3 days, dice per step
MINH=${MINH:-1}; LOSS=${LOSS:-pool}; SUF=""; [ "$MINH" != 1 ] && SUF="${SUF}_h$MINH"; [ "$LOSS" != pool ] && SUF="${SUF}_d$LOSS"
for r in $RUNS; do
  IFS=: read -r p head K <<< "$r"
  name="seq_p${p}_${head}_K${K}_bs${BS}${SUF}_lr3e-4_s0"
  if [ -f results/wildfire/seq.csv ] && grep -q "^${name}," results/wildfire/seq.csv; then echo "have $name"; continue; fi
  prev=""
  for i in $(seq 1 "$LINKS"); do
    cmd=(sbatch --parsable -J "wf_${name}_$i" --time=3:00:00 --cpus-per-task=8 --mem=64G --exclude=$EXC
         ${prev:+--dependency=afterany:$prev} scripts/slurm/run.sh exp.wildfire.seq --patch "$p" --head "$head"
         --K "$K" --bs "$BS" --min_hist "$MINH" --loss "$LOSS" --name "$name" --max_hours 2.6)
    if [ -n "${DRY:-}" ]; then echo "${cmd[*]}"; prev=DRY$i; else prev=$("${cmd[@]}"); fi
  done
  echo "$name: $LINKS links, last $prev"
done
