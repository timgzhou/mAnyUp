#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=kn001,kn010,kn101,kn159
#SBATCH --output=logs/%x_%j.out
# Pack the long dense series into per-split memmaps: data/GEOID-Flood-tileseries-long2/cache/{train,val,test}.{x,json}
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tileseries_cache ser=data/GEOID-Flood-tileseries-long2 splits=${1:-test,val,train}
