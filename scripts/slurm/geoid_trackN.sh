#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn001,kn010,kn101,kn153,kn159
#SBATCH --output=logs/%x_%j.out
# Flood tracking round N (2026-11-11): T = 32 dense series with the event at ANY position.
#   data: data/GEOID-Flood-tileseries-long2 (24 passes before AND after the event scene); train: random window
#     with the event at any feasible position (>= 30 d of history, all passes real); test: every series scored with
#     its event at passes 8 / 12 / 16 / 20 / 24 (ks_eval; per-position results in test.<sel>.per_k)
#   no reference (ref_n 0, head on f_t: change only through the causal attention)
#   BATCH-SHARED absolute budget (budget=batch): q x 4 passes x W^2 x B crops per batch go to the top joint
#     scores of any series, so flood-free series get few crops (train and test, batch 8)
#   labels / CutMix / selection as round L (near_days 30, mix_p .65 flood-centred, val 3-class mIoU)
#   fixed PS SEED        20 ep            -> checkpoints/geoidchange/trkN_fix${PS}_s$SEED.pt
#   fixeds PS STRIDE SEED 20 ep, every STRIDE-th pass (same span) -> trkN_fix${PS}_st${STRIDE}_s$SEED.pt
#   cont  PS SEED        +8 crop-free ep  -> trkN_fix${PS}_cont_s$SEED.pt
#   warm  LR CROP SEED   +8 ep from fix$LR, joint, q .25, scored q .0625/.125/.25 -> trkN_${LR}c${CROP}_s$SEED.pt
#   warmr LR CROP SEED   as warm, q drawn per batch from {.04,.08,.16,.32}, scored .04-.32 -> trkN_${LR}c${CROP}_qr_s$SEED.pt
#   fast_prep=1: raw dB + int8 labels from the workers, normalize on the GPU (bit-identical, ~2x faster)
#   resumable links (resume=1, exit 3 at max_min); a link whose checkpoint exists exits 0 at once
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
CK=checkpoints/geoidchange
M="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 classes=3 data=long \
long_root=data/GEOID-Flood-tileseries-long2/cache T=32 ref_n=0 near_days=30 min_hist=30 mix_p=0.65 mix_ref=0 \
mix_flood=1 q_unit=abs budget=batch ks_eval=8,12,16,20,24 resume=1 max_min=150 fast_prep=1"
case $1 in
  fixed)
    PS=$2; S=$3; N=trkN_fix$PS
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    X=""; [ "$PS" = 16 ] && X="attn=chunk max_min=1000 wall=165"   # S16: 32768 tokens -> chunked attention;
    $M seed=$S lr_ps=$PS q=0 epochs=20 name=$N save=$CK/${N}_s$S.pt $X ;;          # stop before an epoch overruns
  fixeds)   # strided fixed res: same 32-pass window, every STRIDE-th pass anchored on the event (T / STRIDE passes)
    PS=$2; ST=$3; S=$4; N=trkN_fix${PS}_st$ST
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    $M seed=$S lr_ps=$PS q=0 epochs=20 stride=$ST name=$N save=$CK/${N}_s$S.pt max_min=1000 wall=165 ;;
  cont)
    PS=$2; S=$3; N=trkN_fix${PS}_cont; INIT=$CK/trkN_fix${PS}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$PS q=0 epochs=8 init=$INIT name=$N save=$CK/${N}_s$S.pt ;;
  warm)
    LR=$2; CP=$3; S=$4; N=trkN_${LR}c$CP; INIT=$CK/trkN_fix${LR}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$LR crop=$CP q=0.25 epochs=8 init=$INIT train_sel=joint sels=joint \
      qs=0.0625,0.125,0.25 name=$N save=$CK/${N}_s$S.pt ;;
  warmr)   # budget-range: q drawn per batch from {4, 8, 16, 32 %} (val selection at 16 %), scored over the range
    LR=$2; CP=$3; S=$4; N=trkN_${LR}c${CP}_qr; INIT=$CK/trkN_fix${LR}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$LR crop=$CP q=0.16 q_set=0.04,0.08,0.16,0.32 epochs=8 init=$INIT train_sel=joint sels=joint \
      qs=0.04,0.0625,0.08,0.125,0.16,0.25,0.32 name=$N save=$CK/${N}_s$S.pt ;;
esac
