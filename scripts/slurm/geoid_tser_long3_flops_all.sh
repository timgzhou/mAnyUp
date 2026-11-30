#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn007,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# Causal-prefix GMACs for the late event positions (T = k + 1 for k = 24, 28, 31), round O budgets (q_unit=series);
# budget=sample (batch budget pads crop sequences, which count_macs counts; see tiletrack_flops docstring)
#   -> results/geoidchange/tiletrack_O_prefix_flops_late.csv
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidchange.tiletrack_flops long long_root=data/GEOID-Flood-tileseries-long3/cache \
  Ts=9,13,17,21,25,29,32 ref_ns=0 budget=sample q_unit=series qs=0.01,0.02,0.03,0.04,0.06,0.08 \
  combos=128c64,128c32,64c32,64c16 fixed=32,64,128 out=tiletrack_O_prefix_flops_long3
