#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID GRD series, SAME-SCENE subset (labels drawn on GEOID's own S1 post scene;
# exp.geoidchange.samescene), spatial-only mixed resolution. Rows -> results/geoidchange/mixseq.jsonl
# (root=cache_samescene, target, curve, best_epoch, train IoU).
#   fixed PS TARGET SEED            40 epochs, val every 2, best kept
#                                   -> checkpoints/geoidchange/ss_${TARGET}_fix${PS}_s$SEED.pt
#   warm LR CROP TARGET SEED [ARM]  16 epochs from that checkpoint, + coarse-map loss, val every 2;
#                                   ARM = cont | ent12 | ent25 | ent50 | rand12 | rand25 | rand50 | all | q125 (ent12 + rand12)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache_samescene GEOIDCHANGE_WINDOW=366
KIND=$1
M="python -W ignore -u -m exp.geoidchange.mixseq ctx=7 eval_every=2 splits=val,test,train"
if [ "$KIND" = fixed ]; then
  PS=$2; T=$3; S=$4
  $M seed=$S lr_ps=$PS target=$T epochs=40 q=0 name=ss_${T}_fix$PS \
    save=checkpoints/geoidchange/ss_${T}_fix${PS}_s$S.pt
  exit
fi
LR=$2; CP=$3; T=$4; S=$5; ARM=${6:-all}
CK=checkpoints/geoidchange/ss_${T}_fix${LR}_s$S.pt
if [ ! -f "$CK" ]; then echo "missing $CK" >&2; exit 1; fi
W="$M seed=$S lr_ps=$LR crop=$CP target=$T epochs=16 init=$CK m0loss=1"
run() {
  case $1 in
    cont)   $W q=0 name=ss_${T}_fix${LR}_cont ;;
    ent25)  $W sel=entropy q=0.25 name=ss_${T}_${LR}c${CP}_ent_q0.25 ;;
    ent50)  $W sel=entropy q=0.5 name=ss_${T}_${LR}c${CP}_ent_q0.5 ;;
    rand25) $W sel=random q=0.25 name=ss_${T}_${LR}c${CP}_rand_q0.25 ;;
    rand50) $W sel=random q=0.5 name=ss_${T}_${LR}c${CP}_rand_q0.5 ;;
    ent12)  $W sel=entropy q=0.125 name=ss_${T}_${LR}c${CP}_ent_q0.125 ;;
    rand12) $W sel=random q=0.125 name=ss_${T}_${LR}c${CP}_rand_q0.125 ;;
  esac
}
if [ "$ARM" = all ]; then
  for a in cont ent12 ent25 ent50 rand12 rand25 rand50; do run $a; done
elif [ "$ARM" = q125 ]; then
  for a in ent12 rand12; do run $a; done
else
  run $ARM
fi
