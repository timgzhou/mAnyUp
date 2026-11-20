#!/bin/bash
# DailyWildfireCAN S2 L2A + S1 RTC fetch (exp.wildfire.fetch_s12; Planetary Computer, free): every
# tile-year with a sample, eval splits first, all S2 dates <= 50% no data (cap 32), S1 same orbit
# (cap 32) -> /project/6101782/timz/DailyWildfireCAN-S12 (symlink data/DailyWildfireCAN-S12).
# SHARDS CPU chains of LINKS <= 3 h links (resumable: existing tile-years skipped; spare links exit).
#   [SHARDS=48] [LINKS=5] [DRY=1] bash scripts/slurm/wildfire_s12_fetch.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EMAIL=
OUT=/project/6101782/timz/DailyWildfireCAN-S12
mkdir -p "$OUT"; [ -e data/DailyWildfireCAN-S12 ] || ln -s "$OUT" data/DailyWildfireCAN-S12
EXC=kn007,kn018,kn159,kn153,kn101,kn164,kn131,kn016
SHARDS=${SHARDS:-48}; LINKS=${LINKS:-5}
for s in $(seq 0 $((SHARDS - 1))); do
  prev=""
  for i in $(seq 1 "$LINKS"); do
    cmd=(sbatch --parsable -J "wf_s12_${s}_$i" --gres=none --cpus-per-task=8 --mem=32G --time=3:00:00
         --exclude=$EXC ${prev:+--dependency=afterany:$prev} scripts/slurm/run.sh exp.wildfire.fetch_s12
         --shard "$s" --num_shards "$SHARDS" --out data/DailyWildfireCAN-S12 --threads 8 --max_hours 2.6)
    if [ -n "${DRY:-}" ]; then echo "${cmd[*]}"; prev=DRY; else prev=$("${cmd[@]}"); fi
  done
done
echo "$SHARDS shards x $LINKS links queued"
