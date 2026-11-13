#!/bin/bash
# One model for a range of budgets. Per (dataset, pair), seed 0:
#   base  the plotted q_s 1/4 one-run model, evaluated only (no retraining)
#   rq    warm from base, 10 epochs, training q_s log-uniform in [1/8, 1/2] per batch
#   rqx   rq + training time_extra uniform in [0, 0.4] per batch (the season budget)
# Every model is evaluated frozen at q_s 1/8, 1/4, 1/2 with time_extra 0 (base, rq, rqx) and
# 0.2 (base, rqx); thresholds refit on val. Compare with the dedicated q_s 1/8 / 1/2 models.
# Training batch 16 at S6+S3 (q_s 1/2 OOMs at 32), 32 at S8+S4.
# BASEQ=0.5 ARMS=base EVALQ="0.125 0.25" TXS0="0": the dedicated q_s 1/2 model evaluated lower.
#   rs / rst  warm from the BASEQ model, q_s drawn from {1/8, 1/4, 1/2} per batch (rst: and
#             time_extra from {0, 0.2, 0.4}); BASEQ=0.5 ARMS="rs rst" (+ base TXS0=0.2)
#   [DATASETS=..] [SETUPS="s8m4 s6m3"] [BASEQ=0.25] [ARMS="base rq rqx"] [EVALQ=..] [TXS0=..] [DRY=1] bash scripts/slurm/mixres_budget_range.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029
name() { python -c "import sys; from manyup.mixres.config import RunConfig, apply_overrides
print(apply_overrides(RunConfig(), sys.argv[1:]).name())" "$@"; }
sub() {     # sub <job name> <time> <dependency or ""> <args...>
  local j=$1 t=$2 dep=$3; shift 3
  local cmd=(sbatch --parsable -J "$j" --time=$t --cpus-per-task=8 --exclude=$EXC
             ${dep:+--dependency=afterany:$dep} scripts/slurm/run.sh exp.mixres.train "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo DRY; else "${cmd[@]}"; fi
}
n=0
for D in ${DATASETS:-pastis yieldsat_raw}; do
  for S in ${SETUPS:-s8m4 s6m3}; do
    if [ $S = s8m4 ]; then GEO=(model.lr_patch=8 select.crop_px=4); C=c4; P=8; BS=32
    elif [ $S = s16m8 ]; then GEO=(model.lr_patch=16 select.crop_px=8); C=c8; P=16; BS=32
    else GEO=(model.lr_patch=6 select.crop_px=6 model.crop_patch=3); C=c6p3; P=6; BS=16; fi
    COMMON=(task=$D "${GEO[@]}" select.n=0 select.loc_stride=none select.scorer=entropy
            select.allocator=top select.quadrant.lowspace=skip select.quadrant.mode=global
            select.quadrant.space=crop select.quadrant.rank=score select.quadrant.hs_ht=one
            select.quadrant.hs_lt=one select.quadrant.q_t=0.5 model.attn=cross_hr)
    CK=$(ls checkpoints | grep -E "^mixres_${D}_ps${P}_quadg-skip-qs${BASEQ:-0.25}-qt0\.5-hhone-crop-score-xhr-s1o50_n0_${C}_seed0_[0-9a-f]+\.pt$" | head -1)
    [ -n "$CK" ] || { echo "no base checkpoint $D $S" >&2; continue; }
    for A in ${ARMS:-base rq rqx}; do
      case $A in
        base) X=(); TXS=${TXS0:-0 0.2} ;;
        rq)   X=(select.quadrant.q_s_lo=0.125 select.quadrant.q_s_hi=0.5); TXS="0" ;;
        rqx)  X=(select.quadrant.q_s_lo=0.125 select.quadrant.q_s_hi=0.5
                 select.quadrant.tx_hi=0.4); TXS="0 0.2" ;;
        fix)  X=(); TXS="0 0.2" ;;     # control: warm 10 ep at the fixed BASEQ budget
        rs)   X=(select.quadrant.q_s_set=0.125,0.25,0.5); TXS="0" ;;
        rst)  X=(select.quadrant.q_s_set=0.125,0.25,0.5 select.quadrant.tx_set=0,0.2,0.4)
              TXS="0 0.2" ;;
      esac
      dep=""; M=${CK%.pt}
      if [ $A != base ]; then
        TR=("${COMMON[@]}" select.quadrant.q_s=${BASEQ:-0.25} "${X[@]}" train.epochs=10
            train.batch_size=$BS train.init_ckpt=$M train.seed=0)
        M=$(name "${TR[@]}")
        for i in 1 2; do
          dep=$(sub "mxbr_${D}_${S}_${A}_$i" 3:00:00 "$dep" train.max_hours=2.5 "${TR[@]}")
        done
        n=$((n + 1))
      fi
      for Q in ${EVALQ:-0.125 0.25 0.5}; do
        for TX in $TXS; do
          sub "mxbr_${D}_${S}_${A}${BASEQ:-}_eval_q${Q}_tx$TX" 1:00:00 "$dep" "${COMMON[@]}" \
              select.quadrant.q_s=$Q select.quadrant.time_extra=$TX train.batch_size=16 \
              train.init_ckpt=$M train.epochs=0 train.freeze_model=true >/dev/null
          n=$((n + 1))
        done
      done
    done
  done
done
echo "$n jobs / chains queued"
