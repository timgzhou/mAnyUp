#!/bin/bash
# Simplified dedicated MiSTR, warm (plan C, 2026-11-05): every plotted dedicated checkpoint (paper
# figure pairs x q_s 1/8, 1/4, 1/2, seed 0, 4 datasets) fine-tuned with nht + npr (crop embedding
# zeroed on load, no log-months prior), stage 2 only, half the stage-2 epochs. Configs from
# exp.mixres.simpw_configs (each base config rebuilt from the launcher overrides and checked
# against the checkpoint's name / results row). Runs with a checkpoint already are skipped.
# Mail off. <= 3 h links (train.max_hours 2.5, afterany); spare links exit at once.
# SCRATCH=1 (the final paper round, 2026-11-06): the same recipe minus the two components FROM
# SCRATCH (oracle stage 1 + stage 2) at SEEDS (default 0 1 2), chains sized from the base hours.
#   [TASKS="pastis planteur biomassters yieldsat_raw"] [SCRATCH=1 [SEEDS="0 1 2"]] [DRY=1]
#   bash scripts/slurm/mixres_simpw.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn159,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029
sub() {   # sub <job name> <after job or ""> <args...> -> prints the job id
  local name=$1 after=$2; shift 2
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${after:+--dependency=afterany:$after} scripts/slurm/run.sh exp.mixres.train "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY"; else "${cmd[@]}"; fi
}
n=0; j=0
while read -r JOB L CFG NAME DONE; do
  [ "$DONE" = 1 ] && { echo "have $JOB" >&2; continue; }
  prev=""
  for i in $(seq 1 "$L"); do
    prev=$(sub "${JOB}_$i" "$prev" --config "$CFG" train.max_hours=2.5); j=$((j + 1))
  done
  n=$((n + 1))
done < <(python -W ignore -m exp.mixres.simpw_configs --tasks ${TASKS:-pastis planteur biomassters yieldsat_raw} \
           ${SCRATCH:+--scratch --seeds ${SEEDS:-0 1 2}} 2>/dev/null | grep -E "^mxs[ws]_")
echo "$n chains, $j jobs queued"
