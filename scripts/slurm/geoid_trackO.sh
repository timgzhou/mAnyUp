#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=kn001,kn007,kn010,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# Flood tracking round O (2026-11-13): round N + TRAIN-ONLY 4-week gap (gap_days=28: passes within 28 d of the event dropped from training series;
#   the model sees pass indices, not dates) + no flood-ignore label (near_days=0) + CutMix on every flooded series, 10-40 % of the passes
#   (mix_p=1 mix_frac=0.1,0.4) + crop budget q = share of ALL (T-1) x W^2 slots of the series (q_unit=series; training draws q from
#   1/2/4/8 %). Test unchanged (dense series, event at passes 8-24). Names trkO_*.
# (round N header follows)
#   data: data/GEOID-Flood-tileseries-long2 (24 passes before AND after the event scene); train: random window
#     with the event at any feasible position (>= 30 d of history, all passes real); test: every series scored with
#     its event at passes 8 / 12 / 16 / 20 / 24 (ks_eval; per-position results in test.<sel>.per_k)
#   no reference (ref_n 0, head on f_t: change only through the causal attention)
#   BATCH-SHARED absolute budget (budget=batch): q x 4 passes x W^2 x B crops per batch go to the top joint
#     scores of any series, so flood-free series get few crops (train and test, batch 8)
#   labels / CutMix / selection as round L (near_days 30, mix_p .65 flood-centred, val 3-class mIoU)
#   fixed PS SEED        20 ep            -> checkpoints/geoidchange/trkO_fix${PS}_s$SEED.pt
#   fixeds PS STRIDE SEED 20 ep, every STRIDE-th pass (same span) -> trkO_fix${PS}_st${STRIDE}_s$SEED.pt
#   cont  PS SEED        +8 crop-free ep  -> trkO_fix${PS}_cont_s$SEED.pt
#   warm  LR CROP SEED   +8 ep from fix$LR, joint, q .25, scored q .0625/.125/.25 -> trkO_${LR}c${CROP}_s$SEED.pt
#   oracle LR CROP SEED  28 ep from OlmoEarth: 14 oracle-selection warm-up + 14 joint, budget range -> trkO_${LR}c${CROP}_qr_or_s$SEED.pt
#   warmr LR CROP SEED   +8 ep from fix$LR, q (share of the whole series) drawn per batch from {.01,.02,.04,.08}, scored .01-.08 -> trkO_${LR}c${CROP}_qr_s$SEED.pt
#   fast_prep=1: raw dB + int8 labels from the workers, normalize on the GPU (bit-identical, ~2x faster)
#   resumable links (resume=1, exit 3 at max_min); a link whose checkpoint exists exits 0 at once
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source env_setup/env_olmo.sh
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD" TQDM_DISABLE=1
# attn=flex (FlexAttention, 2026-11-22) needs Triton, which the shared venv lacks: install it in this job only
[[ "$*" == *attn=flex* ]] && env PYTHONNOUSERSITE=1 pip install -q --no-index --no-warn-conflicts triton==3.5.0
CK=checkpoints/geoidchange
M="python -W ignore -u -m exp.geoidchange.tiletrack train eval_every=2 classes=3 data=long \
long_root=data/GEOID-Flood-tileseries-long2/cache T=32 ref_n=0 near_days=0 gap_days=28 min_hist=30 mix_p=1 mix_frac=0.1,0.4 mix_ref=0 \
mix_flood=1 q_unit=series budget=batch ks_eval=8,12,16,20,24 resume=1 max_min=150 fast_prep=1"
case $1 in
  fixed)
    PS=$2; S=$3; N=trkO_fix$PS
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    X=""; [ "$PS" = 16 ] && X="attn=chunk ckpt=1 max_min=1000 wall=165"   # S16: 32768 tokens -> chunked attention;
    $M seed=$S lr_ps=$PS q=0 epochs=20 name=$N save=$CK/${N}_s$S.pt $X ;;          # stop before an epoch overruns
  fixeds)   # strided fixed res: same 32-pass window, every STRIDE-th pass anchored on the event (T / STRIDE passes)
    PS=$2; ST=$3; S=$4; N=trkO_fix${PS}_st$ST
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    $M seed=$S lr_ps=$PS q=0 epochs=20 stride=$ST name=$N save=$CK/${N}_s$S.pt max_min=1000 wall=165 ;;
  cont)
    PS=$2; S=$3; N=trkO_fix${PS}_cont; INIT=$CK/trkO_fix${PS}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$PS q=0 epochs=8 init=$INIT name=$N save=$CK/${N}_s$S.pt ;;
  warm)
    LR=$2; CP=$3; S=$4; N=trkO_${LR}c$CP; INIT=$CK/trkO_fix${LR}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    $M seed=$S lr_ps=$LR crop=$CP q=0.25 epochs=8 init=$INIT train_sel=joint sels=joint \
      qs=0.0625,0.125,0.25 name=$N save=$CK/${N}_s$S.pt ;;
  warmr)   # budget-range: q drawn per batch from {4, 8, 16, 32 %} (val selection at 16 %), scored over the range
    LR=$2; CP=$3; S=$4; N=trkO_${LR}c${CP}_qr; INIT=$CK/trkO_fix${LR}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
    X=""; [ "$CP" = 16 ] && X="attn=chunk"   # S16 crops at q 8 % of the series: dense crop mask OOMs -> chunked (exact)
    $M seed=$S lr_ps=$LR crop=$CP q=0.04 q_set=0.01,0.02,0.04,0.08 epochs=8 init=$INIT train_sel=joint sels=joint \
      qs=0.01,0.02,0.03,0.04,0.06,0.08 name=$N save=$CK/${N}_s$S.pt $X ;;
  more)    # 2026-11-20: 20 + 20 instead of 20 + 8 (MiSTR val still best at its last epoch): continue a finished
           # warmr / cont run from its .state (epoch counter, optimizer, RNG) to 20 epochs, exactly as a 20-epoch run.
           #   more SRC_NAME LR CROP SEED  (CROP 0 = fixed cont) -> ${SRC_NAME}20_s$SEED.pt
    SRC=$2; LR=$3; CP=$4; S=$5; N=${SRC}20
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$CK/${N}_s$S.pt.state" ] || cp "$CK/${SRC}_s$S.pt.state" "$CK/${N}_s$S.pt.state" || exit 1
    if [ "$CP" = 0 ]; then
      $M seed=$S lr_ps=$LR q=0 epochs=20 init=$CK/trkO_fix${LR}_s$S.pt name=$N save=$CK/${N}_s$S.pt
    else
      X=""; [ "$CP" = 16 ] && X="attn=chunk"
      $M seed=$S lr_ps=$LR crop=$CP q=0.04 q_set=0.01,0.02,0.04,0.08 epochs=20 init=$CK/trkO_fix${LR}_s$S.pt \
        train_sel=joint sels=joint qs=0.01,0.02,0.03,0.04,0.06,0.08 name=$N save=$CK/${N}_s$S.pt $X
    fi ;;
  oracle)  # 2026-11-20: from OlmoEarth (no fixed init), 14 ep label-oracle selection + 14 ep joint, budget range as warmr
            # (28 ep = the training-matched fixed models, recipe of the other datasets) -> trkO_${LR}c${CROP}_qr_or_s$SEED.pt
    LR=$2; CP=$3; S=$4; N=trkO_${LR}c${CP}_qr_or
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    X=""; [ "$CP" = 16 ] && X="attn=chunk"
    $M seed=$S lr_ps=$LR crop=$CP q=0.04 q_set=0.01,0.02,0.04,0.08 epochs=28 warmup=14 train_sel=joint sels=joint \
      qs=0.01,0.02,0.03,0.04,0.06,0.08 name=$N save=$CK/${N}_s$S.pt $X ;;
  arm)     # 2026-11-22 (GEOID-baseline gap): arm NAME LR CROP SEED [k=v ...]; extra k=v override the defaults (later wins).
           #   CROP 0: fixed res, +8 ep from trkO_fix$LR (q 0), as cont; CROP > 0: warmr defaults (+8 ep from trkO_fix$LR,
           #   budget range .01-.08). Flags: unet=1 (PixUNet pixel head), cls_w=none (unweighted CE = the paper
           #   baselines' loss), q/q_set/qs (budget), ckpt=1 + attn=chunk (finer pairs), bs. -> $CK/${NAME}_s$SEED.pt
    N=$2; LR=$3; CP=$4; S=$5; shift 5; INIT=$CK/trkO_fix${LR}_s$S.pt
    [ -f "$CK/${N}_s$S.pt" ] && { echo "done: $N s$S"; exit 0; }
    [ -f "$INIT" ] || [[ "$*" == *init=* ]] || { echo "missing $INIT" >&2; exit 1; }
    if [ "$CP" = 0 ]; then
      $M seed=$S lr_ps=$LR q=0 epochs=8 init=$INIT name=$N save=$CK/${N}_s$S.pt "$@"
    else
      $M seed=$S lr_ps=$LR crop=$CP q=0.04 q_set=0.01,0.02,0.04,0.08 epochs=8 init=$INIT train_sel=joint sels=joint \
        qs=0.01,0.02,0.03,0.04,0.06,0.08 attn=chunk name=$N save=$CK/${N}_s$S.pt "$@"
    fi ;;
esac
