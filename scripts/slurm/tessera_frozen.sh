#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=2:30:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn159,kn101,kn153
#SBATCH --output=logs/%x_%j.out
# Frozen Tessera-v2-small on PASTIS, ONE configuration: cached embeddings, then the UNet head.
#   sbatch -J tsf_<name> scripts/slurm/tessera_frozen.sh "<config>" [pastis|biomassters]
# Configs: exp/tessera/embed.py docstring. Submit with scripts/slurm/submit_tessera_frozen.sh.
set -uo pipefail
CFG="${1:?config}"
DATASET="${2:-pastis}"
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh || { echo "env setup failed on $(hostname -s)" >&2; exit 1; }
export TQDM_DISABLE=1
echo "node $(hostname -s) config $CFG dataset $DATASET"
python -u -m exp.tessera.embed --config "$CFG" --dataset "$DATASET" --workers 7 || exit $?
python -u -m exp.tessera.head --config "$CFG" --dataset "$DATASET"
