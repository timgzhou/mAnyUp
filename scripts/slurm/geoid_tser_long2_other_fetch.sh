#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --exclude=kn001,kn010,kn101,kn153,kn159
#SBATCH --output=logs/%x_%j.out
# As geoid_tser_long2_fetch.sh (24 passes before AND after the post scene, Planetary Computer, free) for the TEST
# tiles OUTSIDE the same-scene subset (CEMS label not drawn on GEOID's S1 post scene; tile cache
# data/GEOID-Flood-tiles512-other, exp.geoidchange.tilecache subset=other) -> data/GEOID-Flood-tileseries-long2-other
# (-> /project). Fetch only (2026-11-12): not cached / evaluated yet. Resumable: rerun a shard to continue.
#   sbatch -J tsl2o_fetch_s$S scripts/slurm/geoid_tser_long2_other_fetch.sh $S 16
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tileseries_fetch --before 24 --after 24 --src data/GEOID-Flood-tiles512-other \
  --splits test --out data/GEOID-Flood-tileseries-long2-other --shard $1 --num_shards $2 --threads 8 --max_hours 2.8
