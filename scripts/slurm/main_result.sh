#!/bin/bash
# The paper's main result (fig 03), final round: every plotted MiSTR point (resolution pairs x
# q 1/8, 1/4, 1/2, 4 datasets; exp.mistr.mistr_configs) trained from scratch with the method as
# the paper describes it, or (KIND=fixed) every fixed-resolution point it is compared with
# (exp.mistr.fixed_configs: S16-4 Tsea, S16-6 Tmon). Throttled: SLOTS chains at a time (chain k's
# first link waits for chain k - SLOTS's last link). <= 3 h links (max_hours 2.5, afterany; a
# finished run's spare links exit at once). Done runs are skipped. PLANTEUR gets 128 GB so the
# page cache holds its 83 GB train split.
#   [KIND=fixed|terramind (TM_ARGS="--tasks pastis ...", SKIP=<regex of names>)] [TASKS=...] [SEEDS="0"] [SLOTS=12] [PAIRS="16c8 8c4"] [QS="0.25"] [FAMS="sea mon"]
#   [PATCHES="16"] [TASK_MAP="pastis=pastis_clean"] [PREFIX=mxfin] [OVERRIDE="train.warmup=random"]
#   [GRES=gpu:h100:1 (default: run.sh's L40S)] [MEM=<all jobs' mem>]
#   [HOURS_SCALE="pastis=0.8 planteur=0.3 biomassters=0.85 yieldsat_raw=0.35"] [AFTER=<job id>] [DRY=1]
#   bash scripts/slurm/main_result.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131,kn016,kn164   # kn007, kn018: GPU power-brake throttle 2026-11-16 (3.5x slow); kn131: no libmpi, torch import fails (7556082)
SLOTS=${SLOTS:-12}
# PLANTEUR: 128G so the page cache holds its ~83 GB train split after epoch 1 (store reads 2x
# faster warm: 165 -> 80 ms per 32 tiles, job 7545340, 2026-11-12). YieldSAT too: at 64G its
# 34.5 GB store re-read from NFS every epoch (66 GB RSS, 25 samples/s, 2026-11-13); others 64G
sub() {   # sub <job name> <dependency or ""> <mem or ""> <args...> -> prints the job id
  local name=$1 dep=$2 mem=$3; shift 3
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${mem:+--mem=$mem} ${GRES:+--gres=$GRES}
             ${dep:+--dependency=$dep} scripts/slurm/run.sh exp.mistr.train "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY$RANDOM"; else "${cmd[@]}"; fi
}
lasts=()   # last link of every chain queued, in order
n=0; j=0
while read -r JOB L CFG NAME DONE; do
  [ "$DONE" = 1 ] && { echo "have $JOB" >&2; continue; }
  dep=""
  [ ${#lasts[@]} -ge "$SLOTS" ] && dep="afterany:${lasts[$(( ${#lasts[@]} - SLOTS ))]}"
  [ -n "${AFTER:-}" ] && dep="${dep:+$dep,}afterok:$AFTER"   # AFTER=<job id>: e.g. its init checkpoint
  prev=""; mem="${MEM:-}"
  [[ "$NAME" == *_planteur_* || "$NAME" == *_yieldsat_raw_* ]] && mem=128G
  for i in $(seq 1 "$L"); do
    d=${prev:+afterany:$prev}   # link i > 1 waits on link i - 1; link 1 on the throttle dep
    prev=$(sub "${NAME}_$i" "${d:-$dep}" "$mem" --config "$CFG" \
           train.max_hours=2.5); j=$((j + 1))
  done
  lasts+=("$prev"); n=$((n + 1))
done < <(if [ "${KIND:-mistr}" = terramind ]; then   # (TM_ARGS: exp.mistr.terramind_configs args)
           python -W ignore -m exp.mistr.terramind_configs --prefix "${PREFIX:-tm}" ${TM_ARGS:-} \
             2>/dev/null | grep -E "^${PREFIX:-tm}_" | grep -vE "${SKIP:-^$}"
         elif [ "${KIND:-mistr}" = fixed ]; then
           python -W ignore -m exp.mistr.fixed_configs --prefix "${PREFIX:-fxfin}" \
             --tasks ${TASKS:-pastis planteur biomassters yieldsat_raw} --seeds ${SEEDS:-0} \
             ${FAMS:+--fams $FAMS} ${PATCHES:+--patches $PATCHES} \
             ${HOURS_SCALE:+--hours_scale $HOURS_SCALE} ${OVERRIDE:+--override $OVERRIDE} \
             2>/dev/null | grep -E "^${PREFIX:-fxfin}_"
         else
           python -W ignore -m exp.mistr.mistr_configs --prefix "${PREFIX:-mxfin}" \
             --tasks ${TASKS:-pastis planteur biomassters yieldsat_raw} --seeds ${SEEDS:-0} \
             ${PAIRS:+--pairs $PAIRS} ${QS:+--qs $QS} ${TASK_MAP:+--task_map $TASK_MAP} \
             ${HOURS_SCALE:+--hours_scale $HOURS_SCALE} ${OVERRIDE:+--override $OVERRIDE} \
             2>/dev/null | grep -E "^${PREFIX:-mxfin}_"
         fi)
echo "$n chains, $j jobs queued ($SLOTS at a time)"
