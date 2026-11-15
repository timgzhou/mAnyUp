#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# Temporal MiSTR, FIND THE EVENT on 512 px same-scene GEOID quadrants with a same-orbit S1 RTC series
# (exp.geoidchange.tileseq; T = 8 passes, post at a uniform position, fake 12-day calendar).
# Rows -> results/geoidchange/tileseq.jsonl
#   fixed PS SEED                 20 epochs, val every 2, best e2e kept -> checkpoints/geoidchange/ts_fix${PS}_s$SEED.pt
#   warm LR CROP SEED SEL Q NREF  8 epochs from that checkpoint (crops learnt at the true post pass)
#   cont LR SEED                  8 more crop-free epochs (control)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
KIND=$1
M="python -W ignore -u -m exp.geoidchange.tileseq eval_every=2 T=8 max_min=150"
case $KIND in
  fixed)
    PS=$2; S=$3
    BS=8; [ "$PS" -le 16 ] && BS=4
    $M seed=$S lr_ps=$PS q=0 epochs=20 bs=$BS name=ts_fix$PS save=checkpoints/geoidchange/ts_fix${PS}_s$S.pt ;;
  warm)
    LR=$2; CP=$3; S=$4; SEL=$5; Q=$6; NREF=$7
    CK=checkpoints/geoidchange/ts_fix${LR}_s$S.pt
    [ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
    $M seed=$S lr_ps=$LR crop=$CP sel=$SEL q=$Q nref=$NREF epochs=8 init=$CK \
      name=ts_${LR}c${CP}_${SEL}_q${Q}_r$NREF ;;
  cont)
    LR=$2; S=$3
    CK=checkpoints/geoidchange/ts_fix${LR}_s$S.pt
    [ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
    $M seed=$S lr_ps=$LR q=0 epochs=8 init=$CK name=ts_fix${LR}_cont ;;
esac
