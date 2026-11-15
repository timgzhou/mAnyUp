#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID GRD series, ps32 first pass + 16 px crops (2x2 tokens per date on the 64 px chips):
#   fixed SEED   ps32 crop-free 6 epochs, saves checkpoints/geoidchange/grdfix32_s$SEED.pt
#   warm SEED    4 epochs from it, + coarse-map loss: entropy / random at q .25 / .5, and a
#                crop-free continuation control              -> results/geoidchange/mixseq.jsonl
set -uo pipefail
KIND=${1:?fixed|warm}; SEED=${2:?seed}
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366
CK=checkpoints/geoidchange/grdfix32_s$SEED.pt
M="python -W ignore -u -m exp.geoidchange.mixseq seed=$SEED ctx=7 lr_ps=32 crop=16"
if [ "$KIND" = fixed ]; then
  $M name=grdwarm_fix32 epochs=6 q=0 save=$CK
  exit
fi
[ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
W="$M epochs=4 init=$CK m0loss=1"
$W name=grdwarm_fix32_cont q=0
$W name=grdwarm_m0_32c16_ent_q0.25 sel=entropy q=0.25
$W name=grdwarm_m0_32c16_ent_q0.5 sel=entropy q=0.5
$W name=grdwarm_m0_32c16_rand_q0.25 sel=random q=0.25
$W name=grdwarm_m0_32c16_rand_q0.5 sel=random q=0.5
