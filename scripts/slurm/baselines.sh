#!/bin/bash
# The published baselines against MiSTR (docs/baselines.md), compute-controlled, on PASTIS and
# BioMassters. Run from the repo root; results in results/<task>/mistr.csv, tag upsample-* /
# tldr-* / apt-*.
#   calib      exp.baselines.calibrate_apt (APT's stretch + thresholds), first
#   upsample   linear probe on a fixed model's upsampled tokens, per lr: bilinear, AnyUp
#   pred       the fixed model's prediction upsampled, training-free: bilinear, Upsample Anything
#   anyup_ft   AnyUp, the backbone fine-tuned through it (warm lr x 0.1)
#   upa        Upsample Anything, test-time: bilinear's best head, kernels fit per test frame;
#              waits on this call's bilinear runs (ARMS=upa alone: on none)
#   upa_pred   pred's Upsample Anything through the same sharded eval, test only: needs a
#              finished bilinear run; for the tasks where one pass over val + test overruns 3 h
#   tldr       vid-TLDR on the fixed monthly models, evaluation only, one sequence over the months
#   apt        APT at the MiSTR pairs, keep share of coarse patches, warm from the fixed model
# Every arm starts from the round-1 fixed models (scripts/slurm/main_result.sh KIND=fixed:
# checkpoints/fixed_<task>_S<P>T<sea|mon>_ep*_seed<s>_*.pt, coarse head, no months prior); a
# missing one stops the launch. lr: LRS for the linear probes, FT_LRS for AnyUp fine-tuned and
# APT, the best on val drawn (exp.viz.baselines_params). Mail off, <= 3 h links, 8 CPUs.
#   [SEEDS="0 1 2"] [TASKS="pastis biomassters"] [ARMS=...] [DRY=1] [PS="16 8"] [LRS=..] [FT_LRS=..]
#   [FAMS=seasons] [UPSAMPLERS=bilinear] [PRED_UPSAMPLERS=bilinear] [KEEPS=..] [RS=..] [FT_LINKS=n]
#   [SLOTS=16] (BioMassters: PRED_UPSAMPLERS=bilinear + ARMS upa_pred, its UPA pred overruns 3 h)
#   bash scripts/slurm/baselines.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029
sub() {   # sub <job name> <dependency or ""> <module> <args...> -> prints the job id
  local name=$1 dep=$2; shift 2
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${dep:+--dependency=$dep} scripts/slurm/run.sh "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY$RANDOM"; else "${cmd[@]}"; fi
}
# throttle: chain k's first link also waits for chain k - SLOTS's last link (LASTS: a file, as
# chain runs inside $(...) subshells)
SLOTS=${SLOTS:-16}
LASTS=$(mktemp); trap 'rm -f "$LASTS"' EXIT
chain() {  # chain <name> <links> <dependency or ""> <overrides...> -> last job id
  local name=$1 links=$2 dep=$3 id i; shift 3
  local n; n=$(wc -l < "$LASTS")
  if [ "$n" -ge "$SLOTS" ]; then
    local w; w=$(sed -n "$((n - SLOTS + 1))p" "$LASTS")
    dep="${dep:+$dep,}afterany:$w"
  fi
  for i in $(seq 1 "$links"); do
    id=$(sub "bl_${name}_$i" "$dep" exp.mistr.train train.max_hours=2.5 "$@"); dep="afterany:$id"
  done
  echo "$id" >> "$LASTS"
  echo "$id"
}
fixed() {  # fixed <task> <months|seasons> <patch> <seed> -> the round-1 fixed checkpoint's name
  local T=sea; [ "$2" = months ] && T=mon
  local f=(checkpoints/fixed_$1_S$3T${T}_ep*_seed$4_*.pt)
  f=("${f[@]/*_state.pt/}"); f=(${f[@]})
  if [ ${#f[@]} -ne 1 ] || [ ! -e "${f[0]}" ]; then
    [ -n "${DRY:-}" ] && { echo "MISSING_fixed_$1_S$3T${T}_seed$4"; return; }
    echo "no (or several) finished fixed_$1_S$3T${T} seed $4 checkpoint(s): ${f[*]}" >&2
    kill -TERM $$      # (inside $(...): exit would only leave the subshell)
  fi
  basename "${f[0]}" .pt
}
# the baselines keep the fixed models' recipe (coarse head, no prior, no type embedding); one
# token sequence, so joint attention
BASE=(model.attention=joint)
ARMS=${ARMS:-calib upsample anyup_ft tldr apt}
for T in ${TASKS:-pastis biomassters}; do
  case $T in
    pastis)      E=50; LINKS=2; DPS="16 14 12 10 8";   SHARDS=1 ;;
    biomassters) E=10; LINKS=3; DPS="16 14 12 10 8 6"; SHARDS=4 ;;
  esac
  C=(task=$T ${BASE[*]} train.epochs=$E)
  dep=""
  if [[ " $ARMS " == *" calib "* ]]; then
    id=$(sub "bl_calib_$T" "" exp.baselines.calibrate_apt --task "$T"); dep="afterok:$id"
  fi
  for SEED in ${SEEDS:-0}; do
    for P in ${PS:-$DPS}; do
      bil=""
      if [[ " $ARMS " == *" upsample "* ]]; then for U in ${UPSAMPLERS:-bilinear anyup}; do for F in ${FAMS:-seasons months}; do
        for LR in ${LRS:-1e-2 1e-3 1e-4}; do
          id=$(chain "up_${T}_${U}_${F}_p${P}_lr${LR}_s$SEED" $LINKS "" "${C[@]}" model.coarse_patch=$P \
            train.init_from=$(fixed $T $F $P $SEED) train.seed=$SEED train.head_only=1 train.lr=$LR \
            train.batch_size=8 baseline.method=upsample baseline.tokens=$F baseline.upsampler=$U)
          if [ $U = bilinear ]; then bil="$bil:$id"; fi
        done; done; done
      fi
      if [[ " $ARMS " == *" anyup_ft "* ]]; then for LR in ${FT_LRS:-3e-3 1e-3 3e-4}; do
        chain "anyft_${T}_p${P}_lr${LR}_s$SEED" ${FT_LINKS:-$LINKS} "" "${C[@]}" model.coarse_patch=$P \
          train.init_from=$(fixed $T seasons $P $SEED) train.seed=$SEED train.batch_size=8 train.lr=$LR \
          baseline.method=upsample baseline.tokens=seasons baseline.upsampler=anyup >/dev/null
      done; fi
      if [[ " $ARMS " == *" pred "* ]]; then for U in ${PRED_UPSAMPLERS:-bilinear upa}; do
        chain "pred_${T}_${U}_p${P}_s$SEED" 1 "" task=$T ${BASE[*]} model.coarse_patch=$P \
          train.init_from=$(fixed $T seasons $P $SEED) train.seed=$SEED train.epochs=0 \
          train.freeze_model=1 train.batch_size=32 baseline.method=upsample \
          baseline.upsampler=$U baseline.space=predictions >/dev/null
      done
      fi
      for SPACE in features predictions; do
        arm=upa; [ $SPACE = features ] || arm=upa_pred
        [[ " $ARMS " == *" $arm "* ]] || continue
        ids=""
        for i in $(seq 0 $((SHARDS - 1))); do
          id=$(sub "bl_${arm}_${T}_p${P}_${i}of$SHARDS" "${bil:+afterany$bil}" exp.baselines.eval_upa --task $T --patch $P \
               --seed $SEED --space $SPACE --shard $i/$SHARDS); ids="$ids:$id"
        done
        sub "bl_${arm}_${T}_p${P}_merge" "afterok$ids" exp.baselines.eval_upa --task $T --patch $P \
            --seed $SEED --space $SPACE --merge $SHARDS >/dev/null
      done
      if [[ " $ARMS " == *" tldr "* ]]; then
        # upstream's schedules as shares of its 2352 tokens (b16 MSVD, MSRVTT), lighter and heavier
        for R in ${RS:-0.1 0.19,0.1,0.085 0.25,0.085,0.043 0.4,0.1 0.5,0.25,0.125}; do
          chain "tldr_${T}_p${P}_r${R}_s$SEED" 1 "" task=$T ${BASE[*]} model.coarse_patch=$P \
            train.init_from=$(fixed $T months $P $SEED) train.seed=$SEED train.epochs=0 \
            train.freeze_model=1 train.batch_size=8 baseline.method=tldr baseline.tokens=months baseline.r=$R >/dev/null
        done
      fi
      if [[ " $ARMS " == *" apt "* ]] && [ "$P" != 8 ]; then
        for F in ${FAMS_APT:-seasons months}; do for K in ${KEEPS:-0.25 0.5 0.75 0.9}; do
        for LR in ${FT_LRS:-3e-3 1e-3 3e-4}; do
          chain "apt_${T}_${F}_p${P}_k${K}_lr${LR}_s$SEED" $LINKS "$dep" "${C[@]}" model.coarse_patch=$P \
            model.window_px=$((P / 2)) train.init_from=$(fixed $T $F $P $SEED) train.seed=$SEED \
            train.batch_size=8 train.lr=$LR train.compute_split=test train.compute_batches=16 \
            baseline.method=apt baseline.tokens=$F baseline.keep=$K >/dev/null
        done; done; done
      fi
    done
  done
done
