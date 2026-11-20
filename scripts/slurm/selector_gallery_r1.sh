#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn101,kn153,kn159
#SBATCH --job-name=gallery_r1
#SBATCH --output=logs/%x_%j.out
# Paper selector gallery from round-1 MiSTR S8Tsea+S4Tmon q50: scan <= 4000 test tiles per dataset,
# old gallery rules, top 6 drawn -> figures/selector_gallery_r1/<task>/, ranking.txt
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
python -W ignore -u -m exp.viz.selector_gallery_r1 "$@"
