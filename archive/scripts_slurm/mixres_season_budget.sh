#!/bin/bash
# Season budgets on S6+S3 (ps6 seasons, 6 px windows as four ps3 crops), warm from the seed 0
# one-run checkpoint at the same q_s, stage 2 only, 10 epochs (select.quadrant.*):
#   warm     no change: the control for the extra fine-tuning
#   txs      + 0.2 seasons per picked window, to the most uncertain windows (their next season)
#   txw      + 0.2 seasons per picked window, to the (window, season) pairs with most attention
#   jg<g>    every (window, season) pair scored log u_s + g log attention, one global threshold,
#            the base budget (q_s x windows); g 0.25 / 0.5 / 1
#   space    q_s x 1.2 one season (q_s 1/4 only): the compute txs / txw spend, on more windows
# PASTIS + YieldSAT, q_s 1/4 and 1/2 (batch 32 / 16 as the base runs), seed 0. Mail off.
# Seeds > 0 warm from the same seed 0 checkpoint (fine-tune noise only; arms stay paired).
# BioMassters: 5 epochs, 3 links (base epochs ~0.5 h).
#   [DATASETS=..] [QSS=..] [SEEDS=0] [ARMS="warm txs txw jg0.25 jg0.5 jg1 space"] [DRY=1] bash scripts/slurm/mixres_season_budget.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EMAIL=
EXC=kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029
n=0
for D in ${DATASETS:-pastis yieldsat_raw}; do
  for Q in ${QSS:-0.25 0.5}; do
    CK=$(ls checkpoints | grep -E "^mixres_${D}_ps6_quadg-skip-qs${Q}-qt0\.5-hhone-crop-score-xhr-s1o[0-9]+_n0_c6p3_seed0_[0-9a-f]+\.pt$" | head -1)
    [ -n "$CK" ] || { echo "no base checkpoint $D q_s $Q" >&2; continue; }
    BS=$([ $Q = 0.5 ] && echo 16 || echo 32)
    E=10; LINKS="1 2"; [ $D = biomassters ] && { E=5; LINKS="1 2 3"; }
    for SEED in ${SEEDS:-0}; do
    for A in ${ARMS:-warm txs txw jg0.25 jg0.5 jg1 space}; do
      QS=$Q
      case $A in
        warm)  X=() ;;
        txs)   X=(select.quadrant.time_extra=0.2) ;;
        txw)   X=(select.quadrant.time_extra=0.2 select.quadrant.time_rank=weight) ;;
        jg*)   X=(select.quadrant.joint=${A#jg}) ;;
        space) [ $Q = 0.25 ] || continue; X=(); QS=0.3 ;;
        *) echo "unknown arm $A" >&2; exit 1 ;;
      esac
      prev=""
      for i in $LINKS; do
        cmd=(sbatch --parsable -J "mxsb_${D}_s6m3_qs${Q}_${A}_seed${SEED}_$i" --time=3:00:00 --cpus-per-task=8
             --exclude=$EXC ${prev:+--dependency=afterany:$prev} scripts/slurm/run.sh exp.mixres.train
             train.max_hours=2.5 task=$D model.lr_patch=6 select.crop_px=6 model.crop_patch=3
             select.n=0 select.loc_stride=none select.scorer=entropy select.allocator=top
             select.quadrant.lowspace=skip select.quadrant.mode=global select.quadrant.space=crop
             select.quadrant.rank=score select.quadrant.hs_ht=one select.quadrant.hs_lt=one
             select.quadrant.q_t=0.5 select.quadrant.q_s=$QS model.attn=cross_hr
             train.epochs=$E train.batch_size=$BS train.init_ckpt=${CK%.pt} train.seed=$SEED "${X[@]}")
        if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; prev=DRY; else prev=$("${cmd[@]}"); fi
      done
      n=$((n + 1))
    done
    done
  done
done
echo "$n chains queued"
