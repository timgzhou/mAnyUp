#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --exclude=kn001,kn010,kn101,kn159
#SBATCH --output=logs/%x_%j.out
# Long dense same-orbit S1 RTC series (24 passes before the post scene + post + 7 after; Planetary Computer, free)
# for the 512 px GEOID tiles -> data/GEOID-Flood-tileseries-long (-> /project):
#   sbatch -J tsl_fetch_s$S scripts/slurm/geoid_tser_long_fetch.sh $S 48
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tileseries_fetch --before 24 --after 7 --out data/GEOID-Flood-tileseries-long \
  --shard $1 --num_shards $2 --threads 8 --max_hours 2.8
