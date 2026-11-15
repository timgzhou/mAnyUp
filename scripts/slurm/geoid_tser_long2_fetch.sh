#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --exclude=kn001,kn010,kn101,kn159
#SBATCH --output=logs/%x_%j.out
# Long dense same-orbit S1 RTC series, 24 passes before AND after the post scene (event at any position of a
# T = 32 window; Planetary Computer, free) -> data/GEOID-Flood-tileseries-long2 (-> /project):
#   sbatch -J tsl2_fetch_s$S scripts/slurm/geoid_tser_long2_fetch.sh $S 48
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tileseries_fetch --before 24 --after 24 --out data/GEOID-Flood-tileseries-long2 \
  --shard $1 --num_shards $2 --threads 8 --max_hours 2.8
