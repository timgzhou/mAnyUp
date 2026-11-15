#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --exclude=kn001,kn010,kn159
#SBATCH --output=logs/%x_%j.out
# Monthly same-orbit S1 RTC series for the 512 px GEOID tiles (Planetary Computer, free):
#   sbatch -J tsm_fetch_s$S scripts/slurm/geoid_tser_monthly_fetch.sh $S 24
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tileseries_fetch --monthly --shard $1 --num_shards $2 --threads 8 --max_hours 2.8
