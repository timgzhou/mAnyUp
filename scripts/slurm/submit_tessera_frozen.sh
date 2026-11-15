#!/bin/bash
# Frozen Tessera MiSTR round on PASTIS (time-only, per pixel). STAGE=fixed | mistr
#   fixed: the fixed temporal resolutions (fix-sea / fix-mon heads give the entropy maps and the
#          train-split window attention that the 1.5-window and fixattn configs read)
#   mistr: coarse -> fine re-encoding, sea>mon, sea>raw, mon>raw, + controls
set -euo pipefail
cd "$(dirname "$0")/../.."
STAGE="${STAGE:?fixed|mistr}"
if [ "$STAGE" = fixed ]; then
  CFGS="fix-sea fix-mon fix-semi fix-raw fix-uni8 fix-uni16 fix-uni24"
else
  CFGS=""
  for p in "sea>mon" "sea>raw"; do
    CFGS+=" $p-b1-attn $p-b1.5-attn $p-b2-attn $p-b1-rand $p-b1-low $p-b1-fix0 $p-b1-fix1 $p-b1-fix2 $p-b1-fix3 $p-b2-fixattn $p-b1-attn-joint"
  done
  CFGS+=" mon>raw-b1-attn mon>raw-b1.5-attn mon>raw-b2-attn mon>raw-b3-attn mon>raw-b1-rand mon>raw-b1-low"
  CFGS+=" mon>raw-b1-fixattn mon>raw-b2-fixattn mon>raw-b3-fixattn mon>raw-b1-attn-joint"
fi
for c in $CFGS; do
  n="tsf_$(echo "$c" | tr '>.' 'T_')"
  sbatch -J "$n" scripts/slurm/tessera_frozen.sh "$c"
done
