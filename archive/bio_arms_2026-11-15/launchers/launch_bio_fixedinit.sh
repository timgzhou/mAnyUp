#!/bin/bash
# BioMassters, MiSTR initialized from the converged fixed model (2026-11-14, user's workflow):
# each pair's MiSTR starts from round 1's fixed S{c}Tsea (lr 1e-3, 20 epochs) and trains 20
# epochs of the method (one-way attention, no oracle stage: warm-up needs no init_from); control:
# every plotted fixed model continued 20 epochs the same way (init_from itself). lr 1e-3 as round 1.
cd /scratch/timz/mAnyUp
declare -A SEA=([16]=fixed_biomassters_S16Tsea_ep20_seed0_6c573848 [14]=fixed_biomassters_S14Tsea_ep20_seed0_5f4e010c
                [12]=fixed_biomassters_S12Tsea_ep20_seed0_1ec4c40f [10]=fixed_biomassters_S10Tsea_ep20_seed0_230bd4ee
                [8]=fixed_biomassters_S8Tsea_ep20_seed0_7add2b7d [6]=fixed_biomassters_S6Tsea_ep20_seed0_a721d79a
                [4]=fixed_biomassters_S4Tsea_ep20_seed0_d05ce53b)
declare -A MON=([16]=fixed_biomassters_S16Tmon_ep20_seed0_b9f512d9 [14]=fixed_biomassters_S14Tmon_ep20_seed0_d60f08f5
                [12]=fixed_biomassters_S12Tmon_ep20_seed0_a8819bd7 [10]=fixed_biomassters_S10Tmon_ep20_seed0_02ae1a2b
                [8]=fixed_biomassters_S8Tmon_ep20_seed0_5ba1844e [6]=fixed_biomassters_S6Tmon_ep20_seed0_f90a970b)
WARM="train.epochs=20 train.warmup=none train.warmup_epochs=0 train.warmup_windows=0"
for pair in 16c8 14c14p7 12c12p6 10c10p5 8c4 6c6p3; do
  c=${pair%%c*}
  TASKS=biomassters PAIRS="$pair" OVERRIDE="$WARM train.init_from=${SEA[$c]}" \
    HOURS_SCALE="biomassters=1.3" bash scripts/slurm/main_result.sh
done
for ps in 16 14 12 10 8 6 4; do
  KIND=fixed TASKS=biomassters PATCHES=$ps FAMS=sea OVERRIDE="train.epochs=20 train.init_from=${SEA[$ps]}" \
    HOURS_SCALE="biomassters=0.5" bash scripts/slurm/main_result.sh
  [ -n "${MON[$ps]}" ] && KIND=fixed TASKS=biomassters PATCHES=$ps FAMS=mon \
    OVERRIDE="train.epochs=20 train.init_from=${MON[$ps]}" HOURS_SCALE="biomassters=0.5" bash scripts/slurm/main_result.sh
done
