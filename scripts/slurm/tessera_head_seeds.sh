#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn016,kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131,kn164
#SBATCH --output=logs/%x_%j.out
# Appendix seed repeats of fig 17 (Tessera MiSTR, appendixTODO item 4, 2026-11-19): the UNet head
# retrained with other seeds on ONE configuration's cached embeddings (embeddings, pool queries
# and picks stay seed 0's). Rows append to results/tessera/pastis_frozen.csv with their seed.
#   sbatch -J tsseed_<name> scripts/slurm/tessera_head_seeds.sh "<config>" [seeds, default "1 2"]
# Submit all plotted configs: bash scripts/slurm/submit_tessera_head_seeds.sh
set -uo pipefail
CFG="${1:?config}"
SEEDS="${2:-1 2}"
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh || { echo "env setup failed on $(hostname -s)" >&2; exit 1; }
export TQDM_DISABLE=1
echo "node $(hostname -s) config $CFG seeds $SEEDS"
for s in $SEEDS; do
  python -u -m exp.tessera.head --config "$CFG" --heads unet --seed "$s" || exit $?
done
