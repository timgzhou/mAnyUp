#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn010,kn101,kn159
#SBATCH --output=logs/%x_%j.out
# Flood tracking round L (2026-11-11): LONG dense series (exp.geoidchange.tiletrack LongTrack; tileseries_fetch
# --before 24 --after 7) for train, val and test, series length T in {8, 16, 32}:
#   first pass >= 30 d before the event (min_hist), event anywhere after; labels: GEOID label on the event date,
#   permanent water / dry elsewhere, event flood px ignored within 30 d (near_days)
#   CutMix as round R (mix_p .65, boxes on labelled flood, never into pass 0 / the reference)
#   ref_n 0: head(f_t), change only via the causal attention; ref_n 1: head([f_t, f_t - f_0])
#   ABSOLUTE crop budget (q_unit=abs): q x 4 passes x W^2 crops per sequence, whatever T is; q <= .25
#   selection = val 3-class mIoU; resume=1: state per epoch, a link stops at max_min with exit 3, the next
#   chained link (same command, afterany) continues; a link whose final checkpoint exists exits 0 at once
#   fixed T REF PS SEED       20 ep -> checkpoints/geoidchange/trkL_T${T}_r${REF}_fix${PS}_s$SEED.pt
#   cont  T REF PS SEED       +8 crop-free ep from fix$PS -> trkL_T${T}_r${REF}_fix${PS}_cont_s$SEED.pt
#   warm  T REF LR CROP SEED  +8 ep from fix$LR, joint, q .25 -> trkL_T${T}_r${REF}_${LR}c${CROP}_s$SEED.pt
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
CK=checkpoints/geoidchange
M="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 classes=3 data=long near_days=30 min_hist=30 \
mix_p=0.65 mix_ref=0 mix_flood=1 q_unit=abs resume=1 max_min=150"
case $1 in
  fixed)
    T=$2; R=$3; PS=$4; S=$5; N=trkL_T${T}_r${R}_fix$PS
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    $M T=$T ref_n=$R seed=$S lr_ps=$PS q=0 epochs=20 name=$N save=$CK/${N}_s$S.pt ;;
  cont)
    T=$2; R=$3; PS=$4; S=$5; N=trkL_T${T}_r${R}_fix${PS}_cont; INIT=$CK/trkL_T${T}_r${R}_fix${PS}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M T=$T ref_n=$R seed=$S lr_ps=$PS q=0 epochs=8 init=$INIT name=$N save=$CK/${N}_s$S.pt ;;
  warm)
    T=$2; R=$3; LR=$4; CP=$5; S=$6; N=trkL_T${T}_r${R}_${LR}c$CP; INIT=$CK/trkL_T${T}_r${R}_fix${LR}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M T=$T ref_n=$R seed=$S lr_ps=$LR crop=$CP q=0.25 epochs=8 init=$INIT train_sel=joint \
      sels=joint qs=0.0625,0.125,0.25 name=$N save=$CK/${N}_s$S.pt ;;
esac
