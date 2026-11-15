#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn101,kn153,kn159
#SBATCH --job-name=inmask_yieldsat
#SBATCH --output=logs/%x_%j.out
# Test-time select.input_mask check (no retraining): every round-1 YieldSAT MiSTR seed-0 run,
# mask off / on, threshold refit on val each time -> results/yieldsat_raw/input_mask_swap.csv.
# Resumable (finished runs skipped): resubmit if it hits the time limit.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
python -W ignore -u -m exp.mistr.eval_input_mask --task "${1:-yieldsat_raw}"
