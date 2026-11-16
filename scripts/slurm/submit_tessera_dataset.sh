#!/bin/bash
# Frozen Tessera time-only MiSTR round on one dataset: the fixed composite ladder, pool tuning
# per coarse level, task-tuned MiSTR (tattn) at budgets 0.25 .. 3 for every nesting pair.
#   DATASET=planteur scripts/slurm/submit_tessera_dataset.sh
# MiSTR jobs wait for fix-<coarse> (uncertainty maps for b < 1 / 1.5) and pooltune_<coarse>.
set -euo pipefail
cd "$(dirname "$0")/../.."
DATASET="${DATASET:?pastis|planteur|biomassters|yieldsat}"
case "$DATASET" in
  biomassters) LEVELS="sea bimon mon"; PAIRS="sea>mon bimon>mon" ;;
  *)           LEVELS="sea bimon mon semi raw"; PAIRS="sea>mon bimon>mon mon>semi mon>raw semi>raw" ;;
esac
BUDGETS="${BUDGETS:-0.25 0.5 1 1.5 2 3}"
X="--exclude=kn159,kn101,kn153,kn164 --time=3:00:00 --mem=96G"
P="ts${DATASET:0:2}"
name() { echo "${P}_$(echo "$1" | tr '>.' 'T_')"; }
declare -A FIX POOL
for l in $LEVELS; do
  FIX[$l]=$(sbatch --parsable $X -J "$(name fix-$l)" scripts/slurm/tessera_frozen.sh "fix-$l" "$DATASET")
done
for p in $PAIRS; do
  c=${p%%>*}
  [ -n "${POOL[$c]:-}" ] && continue
  POOL[$c]=$(EMAIL= sbatch --parsable $X -J "${P}_pool_$c" scripts/slurm/run.sh exp.tessera.pooltune \
             --dataset "$DATASET" --coarse "$c")
done
echo "$DATASET fixed: ${FIX[*]}  pooltune: ${POOL[*]}"
n=0
for p in $PAIRS; do
  c=${p%%>*}
  for b in $BUDGETS; do
    cfg="$p-b$b-tattn"
    sbatch --parsable $X --dependency=afterok:${FIX[$c]}:${POOL[$c]} -J "$(name "$cfg")" \
      scripts/slurm/tessera_frozen.sh "$cfg" "$DATASET" >/dev/null
    n=$((n + 1))
  done
done
echo "$DATASET: $n MiSTR jobs queued"
