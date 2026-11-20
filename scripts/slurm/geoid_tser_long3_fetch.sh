#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --exclude=kn001,kn007,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# LATE EVENT POSITIONS (App. K, 2026-11-20): as geoid_tser_long2_fetch.sh but 31 passes before the post scene and 7
# after, TEST split only, so the labelled date can sit at timestep 28 or 31 of a T = 32 window (long2 has at most 24
# passes of history). -> data/GEOID-Flood-tileseries-long3 (on /scratch: /project is full). Resumable.
#   sbatch -J tsl3_fetch_s$S scripts/slurm/geoid_tser_long3_fetch.sh $S 16
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tileseries_fetch --before 31 --after 7 --splits test \
  --out data/GEOID-Flood-tileseries-long3 --shard $1 --num_shards $2 --threads 8 --max_hours 2.8
