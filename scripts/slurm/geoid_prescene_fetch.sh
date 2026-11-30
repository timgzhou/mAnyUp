#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH --exclude=kn001,kn007,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# PC RTC copy of GEOID's curated pre-event scene on the same-scene quadrants (GEOID paper baselines, 2026-11-21)
#   sbatch -J prescene_s$S scripts/slurm/geoid_prescene_fetch.sh $S 16      (resumable)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.prescene_fetch --shard $1 --num_shards $2
