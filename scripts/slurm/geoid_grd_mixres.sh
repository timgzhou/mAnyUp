#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
# GEOID segmentation on the GRD series, fixed vs mixed resolution (one seed):
#   fixed: exp.geoidchange.seqseg, ~5 pre-event dates + post (ctx 7, mean reference) at ps16 / 8 / 4,
#          GEOID's pair at ps8 / 4                                  -> results/geoidchange/seqseg.jsonl
#   mixed: exp.geoidchange.mixseq, ps16 or ps8 first pass + crops at every date of the picked
#          windows (entropy / random)                               -> results/geoidchange/mixseq.jsonl
#   sbatch -J grd_fixed_s0 scripts/slurm/geoid_grd_mixres.sh fixed 0
#   sbatch -J grd_mixed_s0 scripts/slurm/geoid_grd_mixres.sh mixed 0
set -uo pipefail
KIND=${1:?fixed|mixed}; SEED=${2:?seed}
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
export GEOIDCHANGE_ROOT=$PWD/data/GEOID-Flood-series-grd/cache GEOIDCHANGE_WINDOW=366
if [ "$KIND" = fixed ]; then
  R="python -W ignore -u -m exp.geoidchange.seqseg seed=$SEED epochs=6 pos=preev"
  $R name=grdfix_ser_ps16 ps=16 ctx=7 ref=mean
  $R name=grdfix_ser_ps8 ps=8 ctx=7 ref=mean
  $R name=grdfix_ser_ps4 ps=4 ctx=7 ref=mean bs=32
  $R name=grdfix_pair_ps8 ps=8 geoid=1 ctx=-1
  $R name=grdfix_pair_ps4 ps=4 geoid=1 ctx=-1 bs=32
else
  M="python -W ignore -u -m exp.geoidchange.mixseq seed=$SEED epochs=6 ctx=7"
  $M name=grdmix_16c8_ent_q0.125 lr_ps=16 crop=8 sel=entropy q=0.125
  $M name=grdmix_16c8_ent_q0.25 lr_ps=16 crop=8 sel=entropy q=0.25
  $M name=grdmix_16c8_ent_q0.5 lr_ps=16 crop=8 sel=entropy q=0.5
  $M name=grdmix_16c8_rand_q0.25 lr_ps=16 crop=8 sel=random q=0.25
  $M name=grdmix_16c4_ent_q0.25 lr_ps=16 crop=4 sel=entropy q=0.25
  $M name=grdmix_16c4_rand_q0.25 lr_ps=16 crop=4 sel=random q=0.25
  $M name=grdmix_8c4_ent_q0.25 lr_ps=8 crop=4 sel=entropy q=0.25
fi
