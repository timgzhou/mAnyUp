#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID GRD series, mixed resolution warm-started from a fixed ps16 series checkpoint
# (exp.geoidchange.mixseq; rows -> results/geoidchange/mixseq.jsonl, names grdwarm_*):
#   fixed SEED          6 epochs crop-free (q=0), saves checkpoints/geoidchange/grdfix16_s$SEED.pt
#   warm SEED VARIANT   4 more epochs from that checkpoint, crops on from the start, lr 1e-4:
#                       plain (blended loss only; + a crop-free continuation control),
#                       m0 (+ CE on the coarse map over the full chip), det (detach_lr)
#   sbatch -J grdw_fix_s0 scripts/slurm/geoid_grd_warm.sh fixed 0
#   sbatch -J grdw_m0_s0 --dependency=afterok:<fix job> scripts/slurm/geoid_grd_warm.sh warm 0 m0
set -uo pipefail
KIND=${1:?fixed|warm}; SEED=${2:?seed}; VAR=${3:-plain}
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366
CK=checkpoints/geoidchange/grdfix16_s$SEED.pt
M="python -W ignore -u -m exp.geoidchange.mixseq seed=$SEED ctx=7 lr_ps=16"
if [ "$KIND" = fixed ]; then
  $M name=grdwarm_fix16 epochs=6 q=0 save=$CK
  exit
fi
[ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
case $VAR in
  plain) X="" ;;
  m0) X="m0loss=1" ;;
  det) X="detach=1" ;;
  *) echo "variant plain|m0|det" >&2; exit 1 ;;
esac
W="$M epochs=4 init=$CK $X"
[ "$VAR" = plain ] && $W name=grdwarm_plain_fix16_cont q=0
$W name=grdwarm_${VAR}_16c8_ent_q0.125 crop=8 sel=entropy q=0.125
$W name=grdwarm_${VAR}_16c8_ent_q0.25 crop=8 sel=entropy q=0.25
$W name=grdwarm_${VAR}_16c8_ent_q0.5 crop=8 sel=entropy q=0.5
$W name=grdwarm_${VAR}_16c8_rand_q0.25 crop=8 sel=random q=0.25
$W name=grdwarm_${VAR}_16c4_ent_q0.25 crop=4 sel=entropy q=0.25
$W name=grdwarm_${VAR}_16c4_rand_q0.25 crop=4 sel=random q=0.25
