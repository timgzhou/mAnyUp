#!/bin/bash
# App. B selector tables under the round-1 protocol (appendixTODO item 2/4, 2026-11-18): the
# stage-1-only warm-up runs first, then each stage-2 arm warm-started from its own stage 1 (afterok
# on the stage-1 chain's last link). Configs + arms: exp.mistr.selector_tables_configs. Done runs
# are skipped; a stage-2 run whose stage 1 is done is queued without a dependency.
#   [SEEDS="0 1 2"] [DRY=1] bash scripts/slurm/selector_tables.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn016,kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131
sub() {   # sub <job name> <dependency or ""> <args...> -> prints the job id
  local name=$1 dep=$2; shift 2
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${dep:+--dependency=$dep} scripts/slurm/run.sh exp.mistr.train "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY$RANDOM"; else "${cmd[@]}"; fi
}
declare -A last   # stage-1 job name -> its chain's last link id
n1=0; n2=0
while read -r KIND JOB CFG NAME DONE DEP; do
  [ "$DONE" = 1 ] && { echo "have $NAME" >&2; continue; }
  if [ "$KIND" = stage1 ]; then
    links=1; [[ "$JOB" == *_8c4_* ]] && links=2     # S8+S4 stage 1: up to ~2 h; a spare link exits at once
    prev=""
    for i in $(seq 1 "$links"); do
      prev=$(sub "${JOB}_$i" "${prev:+afterany:$prev}" --config "$CFG" train.max_hours=2.5)
    done
    last[$JOB]=$prev; n1=$((n1 + 1))
  else
    d=""; [ -n "${last[$DEP]:-}" ] && d="afterok:${last[$DEP]}"
    sub "${JOB}_1" "$d" --config "$CFG" train.max_hours=2.5 >/dev/null; n2=$((n2 + 1))
  fi
done < <(python -W ignore -m exp.mistr.selector_tables_configs --seeds ${SEEDS:-0 1 2} 2>/dev/null)
echo "$n1 stage-1 chains, $n2 stage-2 runs queued"
