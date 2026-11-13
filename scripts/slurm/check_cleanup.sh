#!/bin/bash
# The refactor checks as short jobs (one per task; ~10 min each): exp.mixres.compare_with_tag
# (old code at the reference checkout vs this checkout, one process) + exp.mixres.check_selection.
# Run one task interactively first; these cover the rest. Logs: logs/chk_<task>_<job>.out
#   [TASKS="planteur biomassters yieldsat_raw"] [REF=/scratch/timz/mAnyUp/.worktrees/reference]
#   bash scripts/slurm/check_cleanup.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REF=${REF:-/scratch/timz/mAnyUp/.worktrees/reference}
for T in ${TASKS:-planteur biomassters yieldsat_raw}; do
  sbatch --parsable -J chk_$T --time=0:40:00 --cpus-per-task=8 \
    --exclude=kn159,kn153,kn101 --output=logs/chk_${T}_%j.out \
    --wrap "cd $PWD && source env_setup/env_olmo.sh >/dev/null 2>&1 && \
      python -W ignore -m exp.mixres.compare_with_tag --ref $REF --tasks $T && \
      python -W ignore -m exp.mixres.check_selection --tasks $T"
done
