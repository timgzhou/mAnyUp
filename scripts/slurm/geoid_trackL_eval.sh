#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn001,kn010,kn101,kn159
#SBATCH --output=logs/%x_%j.out
# Eval-only rescoring of a saved round-L checkpoint (epochs=0, init=ckpt): T REF LR CROP SEED NAME QS
#   (CROP 0 = fixed). For runs whose final eval was killed (host OOM at 64G) after the .pt was saved.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
T=$1; R=$2; LR=$3; CP=$4; S=$5; N=$6; QS=${7:-0.0625,0.125,0.25}
A="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 classes=3 data=long near_days=30 min_hist=30 \
mix_p=0.65 mix_ref=0 mix_flood=1 q_unit=abs epochs=0 T=$T ref_n=$R seed=$S lr_ps=$LR \
init=checkpoints/geoidchange/${N}_s$S.pt name=$N"
if [ "$CP" = 0 ]; then $A q=0; else $A crop=$CP q=0.25 sels=joint qs=$QS; fi
