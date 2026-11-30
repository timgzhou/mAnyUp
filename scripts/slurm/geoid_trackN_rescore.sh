#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn001,kn010,kn101,kn153,kn159
#SBATCH --output=logs/%x_%j.out
# Round N eval-only rescoring (per-class scores per event position): NAME LR CROP [key=value ...]
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
[[ "$*" == *attn=flex* ]] && env PYTHONNOUSERSITE=1 pip install -q --no-index --no-warn-conflicts triton==3.5.0   # FlexAttention needs Triton
python -W ignore -u -m exp.geoidchange.trackN_rescore "$@"
