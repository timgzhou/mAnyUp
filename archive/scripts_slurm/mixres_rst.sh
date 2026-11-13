#!/bin/bash
# THE mixed-res recipe, one model per (dataset, pair): one run from scratch (selector schedule as
# mixres_pairs.sh) with nht + npr (no crop embedding, no log-months prior). Stage 1 = label oracle
# at the TOP budget (stage1_n = round(1/2 x windows)); stage 2 = ours with q_s drawn per batch from
# {1/8, 1/4, 1/2} and time_extra from {0, 0.2, 0.4} (rst). After training the same job tests the
# best-val model at every q_s in {1/8, 1/4, 1/2} x time_extra {0, 0.2} (train.eval_budgets,
# thresholds refit on val): 6 extra rows of results/<task>/mixres.csv, no eval jobs.
# E = 50 epochs per stage (biomassters 10). <= 3 h links (train.max_hours 2.5, afterany); a link
# after the run finished exits at once.
#   [DATASETS=planteur] [PAIRS="s16m8 s14m7 s12m6 s10m5 s8m4 s6m3"] [SEEDS=0] [DRY=1] [SMOKE=1]
#   bash scripts/slurm/mixres_rst.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn159,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029
sub() {   # sub <job name> <after job or ""> <overrides...> -> prints the job id
  local name=$1 after=$2; shift 2
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${after:+--dependency=afterany:$after} scripts/slurm/run.sh exp.mixres.train
             train.max_hours=2.5 "$@" ${SMOKE:+train.limit_batches=3 train.seed=999})
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY"; else "${cmd[@]}"; fi
}
pair() {   # pair <name> -> "<season patch> <window px> <crop patch or 0> <links> <batch>"
  case $1 in
    s16m8)  echo 16 8 0 4 32 ;;   s14m7) echo 14 14 7 4 32 ;;  s12m6) echo 12 12 6 4 32 ;;
    s10m5)  echo 10 10 5 5 32 ;;  s8m4)  echo 8 4 0 5 32 ;;    s6m3)  echo 6 6 3 7 16 ;;
    *) echo "unknown pair $1" >&2; exit 1 ;;
  esac
}
QUAD=(select.n=0 select.loc_stride=none select.scorer=entropy select.allocator=top
      select.quadrant.lowspace=skip select.quadrant.mode=global select.quadrant.space=crop
      select.quadrant.rank=score select.quadrant.hs_ht=one select.quadrant.hs_lt=one
      select.quadrant.q_t=0.5 model.attn=cross_hr train.stage1_attn=joint
      model.hr_type=false model.months_prior=false select.quadrant.q_s=0.5
      select.quadrant.q_s_set=0.125,0.25,0.5 select.quadrant.tx_set=0,0.2,0.4
      train.eval_budgets=0.125:0,0.125:0.2,0.25:0,0.25:0.2,0.5:0,0.5:0.2)
n=0
for D in ${DATASETS:-planteur}; do
  E=$([ $D = biomassters ] && echo 10 || echo 50)
  for S in ${PAIRS:-s16m8 s14m7 s12m6 s10m5 s8m4 s6m3}; do
    read -r P C CP L BS <<<"$(pair $S)"
    [ $D = planteur ] && L=$((L + 3))                    # (~1.3 x PASTIS per epoch; nodes vary)
    [ $D = pastis ] && L=$((L + 1))                      # (spare links exit at once)
    [ $D = biomassters ] && L=$((L * 2))                 # (~1 h per epoch)
    NW=$(python3 -c "import math; print(math.ceil(64 / $C) ** 2)")   # crop windows per sample
    for SD in ${SEEDS:-0}; do
      prev=""
      for i in $(seq 1 $L); do
        prev=$(sub "mxrst_${D}_${S}_seed${SD}_$i" "$prev" task=$D model.lr_patch=$P \
               select.crop_px=$C $([ $CP != 0 ] && echo model.crop_patch=$CP) "${QUAD[@]}" \
               train.epochs=$((2 * E)) train.stage1_epochs=$E \
               train.stage1_n=$(python3 -c "print(round(0.5 * $NW))") train.batch_size=$BS \
               train.seed=$SD)
        n=$((n + 1))
      done
    done
  done
done
echo "$n jobs queued"
