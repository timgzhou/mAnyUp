#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn007,kn010,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# GEOID-Flood paper baselines (their TerraTorch configs, S1 RTC) on the same-scene tiles: cfg=... pre=... [seed=]
# Runs in the paper's own venv; resumable (exit 3 at max_min, rerun the same command).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
export HF_HOME=/scratch/timz/.hf PYTHONNOUSERSITE=1
/scratch/timz/ext/geoid-flood/.venv/bin/python -W ignore -u exp/geoidflood/paper_baselines.py "$@"
