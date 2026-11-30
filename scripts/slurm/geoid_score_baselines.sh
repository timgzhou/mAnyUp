#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn001,kn007,kn010,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"

python -W ignore -u -m exp.geoidflood.score_baselines "$@"
