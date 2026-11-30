#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=none
#SBATCH --exclude=kn001,kn007,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# GEOID s2l2a pre-event composites for the same-scene tiles (GEOID paper S2-pre baselines, 2026-11-21).
#   sbatch -J s2fetch_w$S scripts/slurm/geoid_s2_fetch.sh $S 8      (resumable; rerun to continue)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" HF_HUB_DISABLE_PROGRESS_BARS=1
python -u -m exp.geoidflood.fetch_s2_subset --shard $1 --num_shards $2
