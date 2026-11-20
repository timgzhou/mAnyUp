#!/bin/bash
# Init / loss arms (2026-11-15, user): what replaces the oracle stage 1, and explicit coarse +
# fine losses in stage 2. PASTIS + BioMassters, pairs S16+S8 (16c8) and S12+S6 (12c12p6), q.25,
# seed 0, no warm-up, stage 2 = PASTIS 50 ep / BioMassters 40 ep (= init60) at the warm rate.
#   A     OlmoEarth + oracle 50 (round 1)                                  -- exists
#   B     init fixed S<c>Tsea (PASTIS 100 ep; BioMassters 60 ep = init60) -- PASTIS only (Bio: init60)
#   BL    B + train.coarse_loss=1 train.fine_loss=1
#   C     backbone of fixed S<f>Tmon, head of S<c>Tsea (train.init_mix, weight 1)
#   SOUP  1/2 S<c>Tsea + 1/2 S<f>Tmon, head of S<c>Tsea (train.init_mix, weight 0.5)
#   D     a mixed-resolution fixed model from OlmoEarth (train.mixres_patch=f: half the batches
#         at S<f>Tmon, shared weights; PASTIS 100 ep, BioMassters 60 ep), then MiSTR from it
#         (queued afterok on its last link)
#   [ARMS="B BL C SOUP D"] [TASKS_="pastis biomassters"] [DRY=1] bash logs/launch_init_arms.sh
cd /scratch/timz/mAnyUp
declare -A LR=([pastis16]=fixed_pastis_S16Tsea_ep100_seed0_1c2a9a55 [pastis12]=fixed_pastis_S12Tsea_ep100_seed0_859d6087
               [biomassters16]=fixed_biomassters_S16Tsea_warm_ep20_seed0_4cf1f65c [biomassters12]=fixed_biomassters_S12Tsea_warm_ep20_seed0_5d787c1a)
declare -A HR=([pastis16]=fixed_pastis_S8Tmon_ep100_seed0_df8d0c18 [pastis12]=fixed_pastis_S6Tmon_ep100_seed0_13489da0
               [biomassters16]=fixed_biomassters_S8Tmon_warm_ep20_seed0_419f2ed9 [biomassters12]=fixed_biomassters_S6Tmon_warm_ep20_seed0_456ebdd9)
declare -A EP=([pastis]=50 [biomassters]=40)            # stage 2
declare -A FEP=([pastis]=100 [biomassters]=60)          # D's fixed stage
declare -A HS=([pastis]=0.6 [biomassters]=1.0)          # MiSTR hours scale (links resume)
declare -A FHS=([pastis]=2.5 [biomassters]=1.5)         # D fixed hours scale
declare -A PAIR=([16]=16c8 [12]=12c12p6) FINE=([16]=8 [12]=6)
ARMS=${ARMS:-B BL C SOUP D}
for t in ${TASKS_:-pastis biomassters}; do
  WARM="train.epochs=${EP[$t]} train.warmup=none train.warmup_epochs=0 train.warmup_windows=0"
  for c in 16 12; do
    k=$t$c
    for arm in $ARMS; do
      case $arm in
        B)    [ $t = biomassters ] && continue; X="train.init_from=${LR[$k]}" ;;
        BL)   X="train.init_from=${LR[$k]} train.coarse_loss=1 train.fine_loss=1" ;;
        C)    X="train.init_from=${LR[$k]} train.init_mix=${HR[$k]} train.init_mix_weight=1" ;;
        SOUP) X="train.init_from=${LR[$k]} train.init_mix=${HR[$k]} train.init_mix_weight=0.5" ;;
        D)    FX="train.epochs=${FEP[$t]} train.mixres_patch=${FINE[$c]}"
              DNAME=$(KIND=fixed TASKS=$t PATCHES=$c FAMS=sea OVERRIDE="$FX" HOURS_SCALE="$t=${FHS[$t]}" DRY=1 \
                      bash scripts/slurm/main_result.sh 2>&1 | grep -o "fixed_${t}_S${c}Tsea+S${FINE[$c]}Tmon-mix0.5_ep${FEP[$t]}_seed0_[0-9a-f]*" | head -1)
              [ -z "$DNAME" ] && { echo "D: no fixed config for $k" >&2; continue; }
              KIND=fixed TASKS=$t PATCHES=$c FAMS=sea OVERRIDE="$FX" HOURS_SCALE="$t=${FHS[$t]}" \
                bash scripts/slurm/main_result.sh
              if [ -n "${DRY:-}" ]; then AF=DRY; else
                AF=$(squeue -u $USER -h -o "%i %j" | grep " ${DNAME}_" | sort -k2 -V | tail -1 | cut -d' ' -f1); fi
              echo "D $k: $DNAME, MiSTR after job ${AF:-none (done?)}"
              X="train.init_from=$DNAME" ;;
      esac
      AFTER=$([ $arm = D ] && [ -n "${AF:-}" ] && [ "$AF" != DRY ] && echo "$AF") \
        TASKS=$t PAIRS="${PAIR[$c]}" QS=0.25 OVERRIDE="$WARM $X" HOURS_SCALE="$t=${HS[$t]}" \
        bash scripts/slurm/main_result.sh
    done
  done
done
