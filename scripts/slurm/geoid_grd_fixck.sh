#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# Fixed-resolution GRD-series checkpoints (mixseq q=0, 6 epochs) for inspection:
#   sbatch scripts/slurm/geoid_grd_fixck.sh PS SEED   -> checkpoints/geoidchange/grdfix${PS}_s$SEED.pt
set -uo pipefail
PS=${1:?ps}; SEED=${2:-0}; BS=32                          # (as the ps16 / ps32 checkpoints)
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366
python -W ignore -u -m exp.geoidchange.mixseq seed=$SEED ctx=7 lr_ps=$PS epochs=6 q=0 bs=$BS \
  name=grdwarm_fix$PS save=checkpoints/geoidchange/grdfix${PS}_s$SEED.pt
