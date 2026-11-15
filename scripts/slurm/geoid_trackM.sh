#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn010,kn159
#SBATCH --output=logs/%x_%j.out
# Flood tracking, MONTHLY series + temporal CutMix (exp.geoidchange.tiletrack data=monthly), 3 classes, labels only
# from GEOID-Flood (event-date label; elsewhere permanent water / dry; event flood px ignored within 40 d).
#   fixed PS SEED [TAG [extra k=v ...]]          20 ep -> checkpoints/geoidchange/trkM_fix$PS$TAG_s$SEED.pt
#   warm  LR CROP SEED TS [Q]                    8 ep from trkM_fix$LR_s$SEED, trained at q Q (default .25) of all
#                                                sequence slots, scored at q .0625-.25 x joint/spatial/random/post
#   cont  PS SEED                                8 more crop-free epochs from trkM_fix$PS_s$SEED (same extra
#                                                training as warm: the fair fixed-resolution control)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
CK=checkpoints/geoidchange
M="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 T=8 classes=3 data=monthly mix_p=0.5 near_days=40"
case $1 in
  fixed)
    PS=$2; S=$3; TAG=${4:-}; shift $(( $# < 4 ? $# : 4 ))
    $M seed=$S lr_ps=$PS q=0 epochs=20 max_min=140 name=trkM_fix$PS$TAG save=$CK/trkM_fix$PS${TAG}_s$S.pt "$@" ;;
  warm)
    LR=$2; CP=$3; S=$4; TS=$5; Q=${6:-0.25}
    INIT=$CK/trkM_fix${LR}_s$S.pt
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    N=trkM_${LR}c${CP}_q${Q}_t$TS
    $M seed=$S lr_ps=$LR crop=$CP q=$Q q_unit=total epochs=8 max_min=80 init=$INIT train_sel=$TS \
      sels=joint,spatial,random,post qs=0.0625,0.125,0.25 name=$N save=$CK/${N}_s$S.pt ;;
  cont)
    PS=$2; S=$3
    INIT=$CK/trkM_fix${PS}_s$S.pt
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$PS q=0 epochs=8 max_min=80 init=$INIT name=trkM_fix${PS}_cont save=$CK/trkM_fix${PS}_cont_s$S.pt ;;
esac
