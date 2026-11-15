#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn010,kn101,kn159
#SBATCH --output=logs/%x_%j.out
# Flood tracking round R (2026-11-11): as geoid_trackM.sh (monthly series + temporal CutMix, 3 classes, labels only
# from GEOID-Flood) with the agreed protocol changes:
#   mix_ref=0    CutMix never pastes into the reference passes (timesteps 0-2)
#   mix_flood=1  CutMix boxes centred on a labelled-flood pixel (series without flood are not mixed)
#   mix_p=0.65   ~ the same share of mixed samples as 0.5 before (24 % of series have no flood)
#   k_min=3      labelled date at timesteps 3..7 in train AND val (a full 3-pass reference, as at test)
#   ref_eval=1   test = RefTrack: 3 monthly reference passes (~ -90/-60/-30 d) + 5 dense passes
#   checkpoint selection = monthly-val 3-class mIoU
#   fixed PS SEED      20 ep               -> checkpoints/geoidchange/trkR_fix$PS_s$SEED.pt
#   cont  PS SEED      +8 crop-free ep     -> trkR_fix$PS_cont_s$SEED.pt   (the fixed-resolution baseline)
#   warm  LR CROP SEED +8 ep, joint, q .25 -> trkR_${LR}c${CROP}_q0.25_tjoint_s$SEED.pt, scored at q .0625-.25
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
CK=checkpoints/geoidchange
M="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 T=8 classes=3 data=monthly near_days=40 \
mix_p=0.65 mix_ref=0 mix_flood=1 k_min=3 ref_eval=1"
case $1 in
  fixed)
    PS=$2; S=$3
    $M seed=$S lr_ps=$PS q=0 epochs=20 max_min=140 name=trkR_fix$PS save=$CK/trkR_fix${PS}_s$S.pt ;;
  cont)
    PS=$2; S=$3; INIT=$CK/trkR_fix${PS}_s$S.pt
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$PS q=0 epochs=8 max_min=80 init=$INIT name=trkR_fix${PS}_cont save=$CK/trkR_fix${PS}_cont_s$S.pt ;;
  warm)
    LR=$2; CP=$3; S=$4; INIT=$CK/trkR_fix${LR}_s$S.pt
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    N=trkR_${LR}c${CP}_q0.25_tjoint
    $M seed=$S lr_ps=$LR crop=$CP q=0.25 q_unit=total epochs=8 max_min=80 init=$INIT train_sel=joint \
      sels=joint qs=0.0625,0.125,0.25 name=$N save=$CK/${N}_s$S.pt ;;
esac
