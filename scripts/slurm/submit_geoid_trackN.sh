#!/bin/bash
# Round N submitter (T = 32, event anywhere, ref 0, batch budget): per seed fixed 128/64/32 (3 links), then
# afterok: cont 128/64/32 and warm 128c32 / 128c64 (from fix128), 64c32 / 64c16 (from fix64), 2 links each.
#   bash scripts/slurm/submit_geoid_trackN.sh [seeds="0 1"] [dep=afterok:<cache job>]
set -uo pipefail
L=scripts/slurm/geoid_trackN.sh
SEEDS=${1:-"0 1"}; DEP0=${2:-}
chain() {   # chain NLINKS DEP NAME ARGS... -> prints the last job id
  local n=$1 d=$2 name=$3; shift 3; local id=""
  for i in $(seq 1 $n); do
    id=$(sbatch --parsable ${d:+-d $d} -J ${name}_l$i $L "$@")
    d="afterany:$id"
  done
  echo $id
}
for S in $SEEDS; do
  f128=$(chain 3 "$DEP0" trkN_fix128_s$S fixed 128 $S)
  f64=$(chain 3 "$DEP0" trkN_fix64_s$S fixed 64 $S)
  f32=$(chain 3 "$DEP0" trkN_fix32_s$S fixed 32 $S)
  for PS in 128 64 32; do
    eval dep=\$f$PS
    chain 2 afterok:$dep trkN_fix${PS}_cont_s$S cont $PS $S >/dev/null
  done
  chain 2 afterok:$f128 trkN_128c32_s$S warm 128 32 $S >/dev/null
  chain 2 afterok:$f128 trkN_128c64_s$S warm 128 64 $S >/dev/null
  chain 2 afterok:$f64 trkN_64c32_s$S warm 64 32 $S >/dev/null
  chain 2 afterok:$f64 trkN_64c16_s$S warm 64 16 $S >/dev/null
done
