#!/bin/bash
# DailyWildfireCAN go/no-go (appendixTODO item 5): fixed-resolution FireViT from scratch on the
# 3-day protocol (exp.wildfire.train, authors' recipe), patch 16 / 8 / 4, seed 0. Question: does
# a finer patch beat patch 16 at all? Each run = a chain of <= 3 h links (resumable; a finished
# run's spare links exit at once). Results: results/wildfire/vit.csv.
# Head fix (2026-11-19): RUNS entries patch:lr[:head], head in linear / mask / conv (exp/wildfire/vit.py).
#   [RUNS="16:1e-3 8:1e-3 4:1e-3 16:3e-4 8:3e-4"] [LINKS=n] [AFTER=<store build job>] [DRY=1] bash scripts/slurm/wildfire_fixed.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EMAIL=
EXC=kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131,kn164,kn016
RUNS=${RUNS:-"16:1e-3 8:1e-3 4:1e-3 16:3e-4 8:3e-4"}
for r in $RUNS; do
  IFS=: read -r p lr head <<< "$r"; head=${head:-linear}
  name="p${p}_d192x12$([ "$head" = linear ] || echo "_$head")_lr${lr}_s0"
  if [ -f results/wildfire/vit.csv ] && grep -q "^${name}," results/wildfire/vit.csv; then echo "have $name"; continue; fi
  links=${LINKS:-2}; [ "$p" = 4 ] && links=4
  prev=${AFTER:+afterok:$AFTER}
  for i in $(seq 1 $links); do
    cmd=(sbatch --parsable -J "wf_${name}_$i" --time=3:00:00 --cpus-per-task=8 --mem=64G --exclude=$EXC
         ${prev:+--dependency=$prev} scripts/slurm/run.sh exp.wildfire.train --patch "$p" --lr "$lr" --head "$head"
         --name "$name" --max_hours 2.6)
    if [ -n "${DRY:-}" ]; then echo "${cmd[*]}"; j=DRY$i; else j=$("${cmd[@]}"); fi
    prev="afterany:$j"
  done
  echo "$name: $links links, last $j"
done
