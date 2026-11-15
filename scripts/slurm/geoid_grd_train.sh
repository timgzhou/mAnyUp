#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID segmentation with the GRD series (exp.geoidflood.cdse_grd + exp.geoidchange.cache_grd):
# GEOID's pair vs 1 / 4 / 8 / 12 pre-event GRD dates against post (mean reference), one seed.
#   sbatch -J grd_seg_s0 scripts/slurm/geoid_grd_train.sh 0
set -uo pipefail
SEED=${1:?seed}
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366
R="python -W ignore -u -m exp.geoidchange.seqseg seed=$SEED epochs=6 pos=preev"
$R name=grdser_geoidpair geoid=1 ctx=-1
$R name=grdser_K0
$R name=grdser_K3_mean ctx=3 ref=mean
$R name=grdser_K7_mean ctx=7 ref=mean
$R name=grdser_K11_mean ctx=11 ref=mean bs=32
