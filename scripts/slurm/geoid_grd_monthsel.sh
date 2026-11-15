#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID GRD: stage 1 = flood interval from the monthly series (exp.geoidchange.monthsel), stage 2 =
# segmentation around it, trained only on the true interval (mixseq checkpoints).
#   s2mix SEED   mixed stage 2 checkpoint: grdfix16 + 4 warm epochs, m0 loss, 16c8 entropy q .25
#   sel SEED     stage 1 binary + water-aux, 4 epochs; e2e with fixed ps16 stage 2, then the
#                saved selectors re-evaluated with the mixed stage 2 (needs s2mix)
#   -> results/geoidchange/monthsel.jsonl (gsel_*), mixseq.jsonl (grdwarm_m0_16c8_ent_q0.25_save)
set -uo pipefail
KIND=${1:?s2mix|sel}; SEED=${2:?seed}
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366
C=checkpoints/geoidchange
FIX=$C/grdfix16_s$SEED.pt MIX=$C/grdmix16c8_m0_s$SEED.pt
if [ "$KIND" = s2mix ]; then
  python -W ignore -u -m exp.geoidchange.mixseq seed=$SEED ctx=7 lr_ps=16 epochs=4 init=$FIX \
    m0loss=1 crop=8 sel=entropy q=0.25 name=grdwarm_m0_16c8_ent_q0.25_save save=$MIX
  exit
fi
S="python -W ignore -u -m exp.geoidchange.monthsel seed=$SEED epochs=4"
$S name=gsel_bin_fix16 save=$C/gsel_bin_s$SEED.pt stage2=$FIX q=0
$S name=gsel_water_fix16 wl=1 save=$C/gsel_water_s$SEED.pt stage2=$FIX q=0
[ -f "$MIX" ] || { echo "missing $MIX" >&2; exit 1; }
$S name=gsel_bin_mix16c8 init=$C/gsel_bin_s$SEED.pt train=0 stage2=$MIX crop=8 sel=entropy q=0.25
$S name=gsel_water_mix16c8 wl=1 init=$C/gsel_water_s$SEED.pt train=0 stage2=$MIX crop=8 sel=entropy q=0.25
