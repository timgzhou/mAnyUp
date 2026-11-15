#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=1:30:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn001,kn010,kn101,kn153,kn159
#SBATCH --output=logs/%x_%j.out
# Round N flood-over-time figure (exp.viz.geoid_tracklong_offsets), test series, event at passes 8-24, batch budget,
# MiSTR q .25: COMBO OUT -> figures/geoidchange/OUT.pdf + figures/geoidchange/data/OUT.json (64 G host OOMs)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
python -W ignore -u -m exp.viz.geoid_tracklong_offsets T=32 ref_n=0 seed=0 q=0.25 combo=$1 ks=8,12,16,20,24 \
  budget=batch with128=0 prefix=trkN_ long_root=data/GEOID-Flood-tileseries-long2/cache out=$2
