#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn016,kn007,kn018,kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131,kn164
#SBATCH --output=logs/%x_%j.out
# Warm-up ablation x attention probe (2026-11-19): exp.mistr.mech_probe on the 2026-11-12 stage-1
# ablation checkpoints (mxab A = joint label-oracle warm-up, B = no warm-up / one-way from epoch 0,
# C = joint random-window warm-up; PASTIS + PLANTEUR, S16+S8 + S8+S4, q 1/4, seeds 0 1). One job per
# task, runs in sequence (they append to results/<task>/mech_{attn,decoder}.csv).
#   sbatch -J mechw_<task> scripts/slurm/mech_probe_warmup.sh <task> [run names: default the mxab runs]
set -uo pipefail
TASK="${1:?task}"; shift
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh || { echo "env setup failed on $(hostname -s)" >&2; exit 1; }
export TQDM_DISABLE=1
echo "node $(hostname -s) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"
RUNS="$*"
[ -n "$RUNS" ] || RUNS=$(ls checkpoints | grep -E "^mixres_${TASK}_ps(16|8)_quadg-skip-qs0\.25-qt0\.5-hhone-crop-score-xhr-nht-npr-ch(-s1o50|-s1o50rnd)?_n0_c(8|4)_seed[01]_[0-9a-f]{8}\.pt$" | sed 's/\.pt$//')
echo "$(echo "$RUNS" | wc -l) runs"
for r in $RUNS; do
  echo "== $r"
  python -u -m exp.mistr.mech_probe "$r" || echo "FAILED $r"
done
