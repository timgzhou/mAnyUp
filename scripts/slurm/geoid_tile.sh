#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID same-scene 512 px tile PAIRS (exp.geoidchange.tilecache / tilepair), spatial-only mixed
# resolution. Rows -> results/geoidchange/tilepair.jsonl
#   fixed PS TARGET SEED            30 epochs, val every 2, best kept
#                                   -> checkpoints/geoidchange/tp_${TARGET}_fix${PS}_s$SEED.pt
#   warm LR CROP TARGET SEED ARM... 12 epochs from that checkpoint, + coarse-map loss, val every 2;
#                                   each ARM = cont | ent06 | ent12 | ent25 | rand06 | rand12 | rand25
#                                   | ent (= ent06 ent12 ent25) | rand (= rand06 rand12 rand25), run in order
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
KIND=$1
M="python -W ignore -u -m exp.geoidchange.tilepair eval_every=2"
if [ "$KIND" = fixed ]; then
  PS=$2; T=$3; S=$4
  $M seed=$S lr_ps=$PS target=$T epochs=30 q=0 name=tp_${T}_fix$PS \
    save=checkpoints/geoidchange/tp_${T}_fix${PS}_s$S.pt
  exit
fi
LR=$2; CP=$3; T=$4; S=$5; shift 5
CK=checkpoints/geoidchange/tp_${T}_fix${LR}_s$S.pt
if [ ! -f "$CK" ]; then echo "missing $CK" >&2; exit 1; fi
W="$M seed=$S lr_ps=$LR crop=$CP target=$T epochs=12 init=$CK m0loss=1"
run() {
  case $1 in
    cont)   $W q=0 name=tp_${T}_fix${LR}_cont ;;
    ent06)  $W sel=entropy q=0.0625 name=tp_${T}_${LR}c${CP}_ent_q0.0625 ;;
    ent12)  $W sel=entropy q=0.125 name=tp_${T}_${LR}c${CP}_ent_q0.125 ;;
    ent25)  $W sel=entropy q=0.25 name=tp_${T}_${LR}c${CP}_ent_q0.25 ;;
    rand06) $W sel=random q=0.0625 name=tp_${T}_${LR}c${CP}_rand_q0.0625 ;;
    rand12) $W sel=random q=0.125 name=tp_${T}_${LR}c${CP}_rand_q0.125 ;;
    rand25) $W sel=random q=0.25 name=tp_${T}_${LR}c${CP}_rand_q0.25 ;;
    ent)    for a in ent06 ent12 ent25; do run $a; done ;;
    rand)   for a in rand06 rand12 rand25; do run $a; done ;;
    *)      echo "unknown arm $1" >&2 ;;
  esac
}
for a in "$@"; do run "$a"; done
