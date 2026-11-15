#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn010,kn159
#SBATCH --output=logs/%x_%j.out
# Flood tracking (exp.geoidchange.tiletrack): per-pass pseudo-labels, causal coarse pass, joint entropy selector.
#   fixed PS SEED [CAUSAL=1]          20 ep -> checkpoints/geoidchange/trk_fix${PS}[_nc]_s$SEED.pt
#   warm  LR CROP SEED Q TRAIN_SEL    8 ep from trk_fix$LR; eval selectors joint / spatial / random / post
#   evalck NAME LR CROP SEED Q TS [CAUSAL]  eval-only rescore of checkpoints/geoidchange/NAME_s$SEED.pt, rows ev_NAME
#                                     (QS env: budgets, default 0.125,0.25,0.5,1.0 for crop models)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
M="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 T=8 max_min=150"
case $1 in
  fixed)
    PS=$2; S=$3; C=${4:-1}; NC=""; [ "$C" = 0 ] && NC=_nc
    $M seed=$S lr_ps=$PS q=0 epochs=20 causal=$C name=trk_fix$PS$NC \
      save=checkpoints/geoidchange/trk_fix$PS${NC}_s$S.pt ;;
  warm)
    LR=$2; CP=$3; S=$4; Q=$5; TS=$6
    CK=checkpoints/geoidchange/trk_fix${LR}_s$S.pt
    [ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
    $M seed=$S lr_ps=$LR crop=$CP q=$Q epochs=8 init=$CK train_sel=$TS name=trk_${LR}c${CP}_q${Q}_t$TS \
      save=checkpoints/geoidchange/trk_${LR}c${CP}_q${Q}_t${TS}_s$S.pt ;;
  evalck)
    NM=$2; LR=$3; CP=$4; S=$5; Q=$6; TS=$7; C=${8:-1}
    QA=""; [ "$Q" != 0 ] && QA="qs=${QS:-0.125,0.25,0.5,1.0}"
    $M seed=$S lr_ps=$LR crop=$CP q=$Q epochs=0 causal=$C train_sel=$TS init=checkpoints/geoidchange/${NM}_s$S.pt \
      name=ev_$NM $QA ;;
  evalfixed)
    for S in 0 1; do
      for PS in 128 64 32; do
        $M seed=$S lr_ps=$PS q=0 epochs=0 init=checkpoints/geoidchange/trk_fix${PS}_s$S.pt name=ev_trk_fix$PS
      done
      $M seed=$S lr_ps=64 q=0 epochs=0 causal=0 init=checkpoints/geoidchange/trk_fix64_nc_s$S.pt name=ev_trk_fix64_nc
    done ;;
esac
