#!/bin/bash
# Round L submitter: per T x ref_n x seed, fixed 128/64/32 chains (resumable links, afterany), then afterok on the
# last link: cont 64/32 (+8 crop-free ep) and warm 64c32 / 128c32 (joint, abs budget), 2 links each.
#   bash scripts/slurm/submit_geoid_trackL.sh
set -uo pipefail
L=scripts/slurm/geoid_trackL.sh
chain() {   # chain NLINKS DEP NAME ARGS... -> prints the last job id
  local n=$1 dep=$2 name=$3; shift 3; local id="" d=$dep
  for i in $(seq 1 $n); do
    id=$(sbatch --parsable ${d:+-d $d} -J ${name}_l$i $L "$@")
    d="afterany:$id"
    [ $i = 1 ] && [ -n "$dep" ] && d="afterany:$id"
  done
  echo $id
}
for T in 8 16 32; do
  NF=$([ $T = 32 ] && echo 3 || echo 2)
  for R in 0 1; do
    for S in 0 1; do
      f128=$(chain $NF "" trkL_T${T}_r${R}_fix128_s$S fixed $T $R 128 $S)
      f64=$(chain $NF "" trkL_T${T}_r${R}_fix64_s$S fixed $T $R 64 $S)
      f32=$(chain $NF "" trkL_T${T}_r${R}_fix32_s$S fixed $T $R 32 $S)
      chain 2 afterok:$f64 trkL_T${T}_r${R}_fix64_cont_s$S cont $T $R 64 $S >/dev/null
      chain 2 afterok:$f32 trkL_T${T}_r${R}_fix32_cont_s$S cont $T $R 32 $S >/dev/null
      chain 2 afterok:$f64 trkL_T${T}_r${R}_64c32_s$S warm $T $R 64 32 $S >/dev/null
      chain 2 afterok:$f128 trkL_T${T}_r${R}_128c32_s$S warm $T $R 128 32 $S >/dev/null
    done
  done
done
