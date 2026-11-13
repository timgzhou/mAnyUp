#!/bin/bash
# The final MiSTR round (2026-11-12): every plotted dedicated configuration (paper pairs x q_s
# 1/8, 1/4, 1/2, 4 datasets) from scratch with the method as the paper describes it: nht + npr +
# coarse head (-ch), oracle stage 1 then stage 2, train.gpu_data (GPU compositing). Configs from
# exp.mixres.simpw_configs --scratch; chains sized from the base runs' hours x HOURS_SCALE.
# Throttled: SLOTS chains run at a time (chain k's first link waits for chain k - SLOTS's last
# link), so the queue never holds more than SLOTS eligible runs. <= 3 h links (max_hours 2.5,
# afterany; a finished run's spare links exit at once). Mail off. Done runs are skipped.
# KIND=fixed: the fixed-resolution baselines instead (exp.mixres.fixed_configs: every fixed point
# the paper figure draws; [FAMS="sea mon"] [PATCHES="16"]), same throttle and resources.
# OVERRIDE="train.stage1_epochs=0": dotted overrides on every MiSTR config (ablation arms).
#   [KIND=fixed] [TASKS=...] [SEEDS="0"] [SLOTS=12] [PAIRS="16c8 8c4"] [QS="0.25"] [TASK_MAP="pastis=pastis_clean"]
#   [PREFIX=mxfin] [HOURS_SCALE="pastis=0.6 planteur=0.4 biomassters=0.8 yieldsat_raw=0.4"] [DRY=1]
#   bash scripts/slurm/mixres_final.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029
SLOTS=${SLOTS:-12}
# PLANTEUR: 128G so the page cache holds its ~83 GB train split after epoch 1 (store reads 2x
# faster warm: 165 -> 80 ms per 32 tiles, job 7545340, 2026-11-12); others keep run.sh's 64G
sub() {   # sub <job name> <dependency or ""> <mem or ""> <args...> -> prints the job id
  local name=$1 dep=$2 mem=$3; shift 3
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${mem:+--mem=$mem}
             ${dep:+--dependency=$dep} scripts/slurm/run.sh exp.mixres.train "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY$RANDOM"; else "${cmd[@]}"; fi
}
lasts=()   # last link of every chain queued, in order
n=0; j=0
while read -r JOB L CFG NAME DONE; do
  [ "$DONE" = 1 ] && { echo "have $JOB" >&2; continue; }
  dep=""
  [ ${#lasts[@]} -ge "$SLOTS" ] && dep="afterany:${lasts[$(( ${#lasts[@]} - SLOTS ))]}"
  prev=""; mem=""
  [[ "$CFG" == *_planteur_* ]] && mem=128G
  for i in $(seq 1 "$L"); do
    d=${prev:+afterany:$prev}   # link i > 1 waits on link i - 1; link 1 on the throttle dep
    prev=$(sub "${JOB}_$i" "${d:-$dep}" "$mem" --config "$CFG" \
           train.max_hours=2.5); j=$((j + 1))
  done
  lasts+=("$prev"); n=$((n + 1))
done < <(if [ "${KIND:-mistr}" = fixed ]; then
           python -W ignore -m exp.mixres.fixed_configs --prefix "${PREFIX:-fxfin}" \
             --tasks ${TASKS:-pastis planteur biomassters yieldsat_raw} --seeds ${SEEDS:-0} \
             ${FAMS:+--fams $FAMS} ${PATCHES:+--patches $PATCHES} \
             ${HOURS_SCALE:+--hours_scale $HOURS_SCALE} 2>/dev/null | grep -E "^${PREFIX:-fxfin}_"
         else
           python -W ignore -m exp.mixres.simpw_configs --scratch --coarse_head --gpu_data \
             --prefix "${PREFIX:-mxfin}" --out checkpoints/configs/final \
             --tasks ${TASKS:-pastis planteur biomassters yieldsat_raw} --seeds ${SEEDS:-0} \
             ${PAIRS:+--pairs $PAIRS} ${QS:+--qs $QS} ${TASK_MAP:+--task_map $TASK_MAP} \
             ${HOURS_SCALE:+--hours_scale $HOURS_SCALE} ${OVERRIDE:+--override $OVERRIDE} \
             2>/dev/null | grep -E "^${PREFIX:-mxfin}_"
         fi)
echo "$n chains, $j jobs queued ($SLOTS at a time)"
