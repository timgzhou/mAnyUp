#!/bin/bash
# Appendix seed repeats of fig 10's T_year points (legacy finetune_inject runs, appendixTODO item 4,
# 2026-11-19): fixed S16 T_year, seeds 1 2, PASTIS / BioMassters / YieldSAT / PLANTEUR, with seed 0's
# exact args (scripts/slurm/inject.sh round 48: --readout native_set --batch_size 8 --selector none;
# PLANTEUR as jobs 7792486-88). Submitted from the reference worktree (legacy code), 3-link chains;
# rows land in .worktrees/reference/results/<task>/inject_fft.csv -> copy to results/<task>/.
#   [SEEDS="1 2"] [DRY=1] bash scripts/slurm/fig10_year_seeds.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.worktrees/reference"
EXC=kn016,kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131,kn164
n=0
for T in pastis biomassters yieldsat_raw planteur; do
  case $T in biomassters) EP=10 ;; *) EP=50 ;; esac
  MEM=""; [[ $T == planteur || $T == yieldsat_raw ]] && MEM=128G
  for S in ${SEEDS:-1 2}; do
    [ -f checkpoints/inject_fft_${T}_tiny_none_native_set_lryear_lr0.001_ep${EP}_seed$S.pt ] && { echo "have $T seed $S"; continue; }
    prev=""
    for i in 1 2 3; do
      cmd=(sbatch --parsable -J "f10_${T:0:3}_year_s${S}_$i" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
           ${MEM:+--mem=$MEM} ${prev:+--dependency=afterany:$prev}
           scripts/slurm/run.sh exp.upsamplers.finetune_inject --task $T --epochs $EP --selector none
           --readout native_set --batch_size 8 --lr_patch 16 --lr_steps year --num_workers 7
           --max_hours 2.5 --seed $S)
      if [ -n "${DRY:-}" ]; then echo "${cmd[*]}"; prev=DRY$i; else prev=$("${cmd[@]}"); fi
    done
    echo "$T seed $S: chain ending $prev"; n=$((n + 1))
  done
done
echo "$n chains"
