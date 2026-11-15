#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn010,kn159
#SBATCH --output=logs/%x_%j.out
# Temporal MiSTR round 2 (exp.geoidchange.tileseq): early floods. TAG selects the target / reference setup:
#   en = ref=early near=1 (main)   n = near=1 only (causal ref)   e = ref=early only
#   fixed TAG PS SEED                   20 ep -> checkpoints/geoidchange/ts2${TAG}_fix${PS}_s$SEED.pt
#   warm  TAG LR CROP SEED SEL Q TTSEL  8 ep from that checkpoint; TTSEL = near (crops also learnt at a pick
#                                       within one pass of post) | oracle (only at post)
#   cont  TAG LR SEED                   8 crop-free epochs
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
KIND=$1; TAG=$2
case $TAG in
  en) XA="ref=early near=1" ;;
  n)  XA="near=1" ;;
  e)  XA="ref=early" ;;
  *)  echo "unknown TAG $TAG" >&2; exit 1 ;;
esac
TS=${TSCORE:-max}; SUF=""; [ "$TS" != max ] && SUF="_$TS"     # TSCORE=rise: onset score
TT_=${T:-8}; GP=${GAP:-0}; WS=""                                # T / GAP env: window length, min days
[ "$TT_" != 8 ] || [ "$GP" != 0 ] && WS="_T${TT_}g$GP"           # between kept passes (suffix _T6g10)
TAG0=$TAG; TAG=$TAG$WS
M="python -W ignore -u -m exp.geoidchange.tileseq eval_every=2 T=$TT_ gap=$GP max_min=150 $XA tscore=$TS"
case $KIND in
  fixed)
    PS=$3; S=$4
    $M seed=$S lr_ps=$PS q=0 epochs=20 name=ts2${TAG}_fix$PS save=checkpoints/geoidchange/ts2${TAG}_fix${PS}_s$S.pt ;;
  warm)
    LR=$3; CP=$4; S=$5; SEL=$6; Q=$7; TT=$8
    CK=checkpoints/geoidchange/ts2${TAG}_fix${LR}_s$S.pt
    [ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
    $M seed=$S lr_ps=$LR crop=$CP sel=$SEL q=$Q epochs=8 init=$CK train_tsel=$TT \
      name=ts2${TAG}_${LR}c${CP}_${SEL}_q${Q}_t$TT$SUF \
      save=checkpoints/geoidchange/ts2${TAG}_${LR}c${CP}_${SEL}_q${Q}_t$TT${SUF}_s$S.pt ;;
  evalck)     # EVALCK CKPT NAME LR [extra args]: re-score a saved checkpoint, no training
    CK=$3; NM=$4; LR=$5; shift 5
    $M lr_ps=$LR epochs=0 init=$CK name=$NM "$@" ;;
  cont)
    LR=$3; S=$4
    CK=checkpoints/geoidchange/ts2${TAG}_fix${LR}_s$S.pt
    [ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
    $M seed=$S lr_ps=$LR q=0 epochs=8 init=$CK name=ts2${TAG}_fix${LR}_cont ;;
esac
