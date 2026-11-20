#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --job-name=psc
#SBATCH --output=logs/%x_%j.out
# Fig 26 per-sample compute: python -m exp.viz.per_sample_compute --task <task>
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
python -W ignore -u -m exp.viz.per_sample_compute "$@"
