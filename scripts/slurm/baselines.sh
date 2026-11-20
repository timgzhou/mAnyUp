#!/bin/bash
# The published baselines against MiSTR (docs/baselines.md), compute-controlled, on PASTIS and
# BioMassters. Run from the repo root; results in results/<task>/mistr.csv, tag upsample-* /
# tldr-* / apt-*.
#   calib      exp.baselines.calibrate_apt (APT's stretch + thresholds), first
#   upsample   linear probe on a fixed model's upsampled tokens, per lr: bilinear, AnyUp
#   pred       the fixed model's prediction upsampled, training-free: bilinear, Upsample Anything
#   anyup_lr   AnyUp fine-tuned, the lr sweep (S$SWEEP_P only; FT_LRS)
#   anyup_ft   AnyUp, the backbone fine-tuned through it (warm lr x 0.1), every P at ANYUP_LR
#              (OUT_PX=o: output on o x o px cells, baseline.out_px)
#   upa        Upsample Anything, test-time: bilinear's best head, kernels fit per test frame;
#              waits on this call's bilinear runs (ARMS=upa alone: on none)
#   upa_pred   pred's Upsample Anything through the same sharded eval, test only: needs a
#              finished bilinear run; for the tasks where one pass over val + test overruns 3 h
#   tldr       vid-TLDR on the fixed monthly models, evaluation only, one sequence over the months
#   tldr_lr    vid-TLDR fine-tuned with merging (our extension), the lr sweep (S$SWEEP_P, mid r)
#   tldr_ft    vid-TLDR fine-tuned with merging, every P and schedule at TLDR_LR
#   apt_lr     APT, the lr sweep (S$SWEEP_P seasons, keep .5, entropy)
#   apt        APT at the MiSTR pairs, keep share of coarse patches x scorer (entropy, laplacian),
#              warm from the fixed model, at APT_LR
# Every arm starts from the round-1 fixed models (scripts/slurm/main_result.sh KIND=fixed:
# checkpoints/fixed_<task>_S<P>T<sea|mon>_ep*_seed<s>_*.pt, coarse head, no months prior); a
# missing one stops the launch. lr: LRS for the linear probes, FT_LRS for AnyUp fine-tuned and
# APT, the best on val drawn (exp.viz.baselines_params). Mail off, <= 3 h links, 8 CPUs.
#   [BS=64] (fine-tuned arms' batch, default 8: BioMassters 64 from 2026-11-13, batch 8 left the
#   GPU idle; lr re-swept at 64)
#   [SEEDS="0 1 2"] [TASKS="pastis biomassters"] [ARMS=...] [DRY=1] [PS="16 8"] [LRS=..] [FT_LRS=..]
#   [FAMS=seasons] [UPSAMPLERS=bilinear] [PRED_UPSAMPLERS=bilinear] [KEEPS=..] [RS=..] [FT_LINKS=n]
#   [SLOTS=16] (BioMassters: PRED_UPSAMPLERS=bilinear + ARMS upa_pred, its UPA pred overruns 3 h)
#   bash scripts/slurm/baselines.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source env_setup/env_olmo.sh >/dev/null 2>&1
export EMAIL=
EXC=kn159,kn153,kn117,kn104,kn101,kn001,kn161,kn112,kn140,kn088,kn010,kn029,kn131   # kn131: no libmpi, torch import fails (7556082)
sub() {   # sub <job name> <dependency or ""> <module> <args...> -> prints the job id
  local name=$1 dep=$2; shift 2
  local mem=""; [[ "$name" == *_yieldsat_raw_* ]] && mem=128G     # (as main_result.sh)
  local cmd=(sbatch --parsable -J "$name" --time=3:00:00 --cpus-per-task=8 --exclude=$EXC
             ${mem:+--mem=$mem} ${dep:+--dependency=$dep} scripts/slurm/run.sh "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}" >&2; echo "DRY$RANDOM"; else "${cmd[@]}"; fi
}
# throttle: chain k's first link also waits for chain k - SLOTS's last link (LASTS: a file, as
# chain runs inside $(...) subshells)
SLOTS=${SLOTS:-16}
LASTS=$(mktemp); FDEP=$(mktemp); trap 'rm -f "$LASTS" "$FDEP"' EXIT
chain() {  # chain <name> <links> <dependency or ""> <overrides...> -> last job id
  local name=$1 links=$2 dep=$3 id i; shift 3
  local fd; fd=$(cat "$FDEP"); : > "$FDEP"      # the unfinished fixed model this chain starts from
  dep="${dep:+$dep${fd:+,}}$fd"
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
fixed() {  # fixed <task> <months|seasons> <patch> <seed> -> the round-1 fixed model's name
  # Finished: its checkpoint. Not yet: its name from the round-1 config (main_result.sh KIND=fixed
  # wrote checkpoints/configs/final/<name>.json) and, through $FDEP, an afterok on the last queued
  # link of its chain, which the next chain call adds to its first link.
  local T=sea; [ "$2" = months ] && T=mon
  local pat="^fixed_$1_S$3T${T}_ep[0-9]+_seed$4_[0-9a-f]+"
  # (lr-sweep runs, main_result.sh OVERRIDE=train.lr=..., share the pattern: keep the round-1 run,
  # the one at the default lr $FIXED_LR, so the baselines warm-start from the plotted model)
  round1() { while read -r n; do [ -z "$n" ] && continue
      python3 -c "import json,sys; sys.exit(json.load(open('checkpoints/configs/final/${n%.*}.json'))['train']['lr'] != ${FIXED_LR:-1e-3})" 2>/dev/null && echo "$n"
    done; }
  local ck; ck=$(ls checkpoints/ | grep -E "$pat\.pt$" | round1 || true)
  if [ -n "$ck" ] && [ "$(wc -l <<< "$ck")" = 1 ]; then basename "$ck" .pt; return; fi
  local cf; cf=$(ls checkpoints/configs/final/ | grep -E "$pat\.json$" | round1 || true)
  local name=${cf%.json} id=""
  if [ -n "$cf" ] && [ "$(wc -l <<< "$cf")" = 1 ]; then
    id=$(squeue -u "$USER" -h -o '%i %j' | awk -v n="$name" '
      index($2, n "_") == 1 { k = substr($2, length(n) + 2) + 0; if (k >= best) { best = k; id = $1 } }
      END { print id }')
  fi
  if [ -z "$id" ]; then
    echo "fixed_$1_S$3T${T} seed $4: no finished checkpoint and no queued chain (config: ${cf:-none})" >&2
    kill -TERM $$      # (inside $(...): exit would only leave the subshell)
  fi
  echo "afterok:$id" > "$FDEP"
  echo "$name"
}
# the baselines keep the fixed models' recipe (coarse head, no prior, no type embedding); one
# token sequence, so joint attention
BASE=(model.attention=joint)
ARMS=${ARMS:-calib upsample anyup_lr tldr tldr_lr apt_lr}
SWEEP_P=${SWEEP_P:-12}
for T in ${TASKS:-pastis biomassters}; do
  case $T in
    pastis)      E=50; LINKS=2; DPS="16 14 12 10 8";   SHARDS=1 ;;
    biomassters) E=10; LINKS=3; DPS="16 14 12 10 8 6"; SHARDS=4 ;;
    yieldsat_raw) E=50; LINKS=2; DPS="16 12 8";        SHARDS=1 ;;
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
      # fine-tuned methods, sweep once: *_lr arms train the method's S$SWEEP_P configuration at
      # every FT_LRS; the main arm trains every configuration at the best one (exp.baselines.best_lr)
      for arm in anyup_lr anyup_ft; do
        [[ " $ARMS " == *" $arm "* ]] || continue
        if [ $arm = anyup_lr ]; then [ "$P" = "$SWEEP_P" ] || continue; LRL=${FT_LRS:-3e-3 1e-3 3e-4}
        else LRL=${ANYUP_LR:?ARMS anyup_ft: set ANYUP_LR (exp.baselines.best_lr)}; fi
        for LR in $LRL; do
          chain "anyft_${T}_p${P}${OUT_PX:+_o$OUT_PX}_lr${LR}${BS:+_b$BS}_s$SEED" ${FT_LINKS:-$LINKS} "" "${C[@]}" model.coarse_patch=$P \
            train.init_from=$(fixed $T seasons $P $SEED) train.seed=$SEED train.batch_size=${BS:-8} train.lr=$LR \
            baseline.method=upsample baseline.tokens=seasons baseline.upsampler=anyup \
            ${OUT_PX:+baseline.out_px=$OUT_PX} >/dev/null
        done
      done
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
      # upstream's schedules as shares of its 2352 tokens (b16 MSVD, MSRVTT, ANet one layer,
      # DiDeMo four layers), lighter and heavier
      RSL=${RS:-0.1 0.21 0.19,0.1,0.085 0.25,0.085,0.043 0.1,0.065,0.065,0.065 0.4,0.1}
      if [[ " $ARMS " == *" tldr "* ]]; then     # training-free (upstream's protocol)
        for R in $RSL; do
          chain "tldr_${T}_p${P}_r${R}_s$SEED" 1 "" task=$T ${BASE[*]} model.coarse_patch=$P \
            train.init_from=$(fixed $T months $P $SEED) train.seed=$SEED train.epochs=0 \
            train.freeze_model=1 train.batch_size=8 baseline.method=tldr baseline.tokens=months baseline.r=$R >/dev/null
        done
      fi
      for arm in tldr_lr tldr_ft; do              # fine-tuned with merging (our extension)
        [[ " $ARMS " == *" $arm "* ]] || continue
        if [ $arm = tldr_lr ]; then [ "$P" = "$SWEEP_P" ] || continue; LRL=${FT_LRS:-3e-3 1e-3 3e-4}
          RL=0.25,0.085,0.043
        else LRL=${TLDR_LR:?ARMS tldr_ft: set TLDR_LR (exp.baselines.best_lr)}; RL=$RSL; fi
        for LR in $LRL; do for R in $RL; do
          chain "tldrft_${T}_p${P}_r${R}_lr${LR}${BS:+_b$BS}_s$SEED" $LINKS "" "${C[@]}" model.coarse_patch=$P \
            train.init_from=$(fixed $T months $P $SEED) train.seed=$SEED train.batch_size=${BS:-8} train.lr=$LR \
            baseline.method=tldr baseline.tokens=months baseline.r=$R >/dev/null
        done; done
      done
      for arm in apt_lr apt; do
        [[ " $ARMS " == *" $arm "* ]] && [ "$P" != 8 ] || continue
        if [ $arm = apt_lr ]; then [ "$P" = "$SWEEP_P" ] || continue
          LRL=${FT_LRS:-3e-3 1e-3 3e-4}; FL=seasons; KL=0.5; SL=entropy
        else LRL=${APT_LR:?ARMS apt: set APT_LR (exp.baselines.best_lr)}; FL=${FAMS_APT:-seasons months}
          KL=${KEEPS:-0.25 0.5 0.75}; SL=${SCORERS:-entropy laplacian}; fi
        for LR in $LRL; do for F in $FL; do for K in $KL; do for SC in $SL; do
          chain "apt_${T}_${F}_p${P}_k${K}_${SC}_lr${LR}${BS:+_b$BS}_s$SEED" $LINKS "$dep" "${C[@]}" model.coarse_patch=$P \
            model.window_px=$((P / 2)) train.init_from=$(fixed $T $F $P $SEED) train.seed=$SEED \
            train.batch_size=${BS:-8} train.lr=$LR train.compute_split=test train.compute_batches=16 \
            baseline.method=apt baseline.tokens=$F baseline.keep=$K baseline.scorer=$SC >/dev/null
        done; done; done; done
      done
    done
  done
done
