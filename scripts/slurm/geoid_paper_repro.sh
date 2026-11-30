#!/bin/bash
#SBATCH --account=aip-gpleiss
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=kn001,kn007,kn010,kn016,kn018,kn101,kn117,kn153,kn159,kn164
#SBATCH --output=logs/%x_%j.out
# GEOID-Flood paper REPRODUCTION (2026-11-21): their unmodified CLI + config on our local copy of their GRD tiles
# (data_tiles_s256_st128_local.csv: local tiles only, train chips subsampled 1/4). Chained links resume from
# last.ckpt; when training is done (best ckpt + no last-epoch progress) the link runs their 3-class eval.
#   sbatch -J repro_early_s1_l1 scripts/slurm/geoid_paper_repro.sh early_s1_finetune
set -uo pipefail
CFG=$1
cd /scratch/timz/ext/geoid-flood
export HF_HOME=/scratch/timz/.hf PYTHONNOUSERSITE=1
WD=workdir_repro/$CFG
mkdir -p configs/fusion_local
sed 's/metadata_filename: data_tiles_s256_st128.csv/metadata_filename: data_tiles_s256_st128_local.csv/' \
  configs/fusion/$CFG.yaml > configs/fusion_local/$CFG.yaml          # only change: our local tile inventory
grep -q data_tiles_s256_st128_local.csv configs/fusion_local/$CFG.yaml || { echo "metadata override failed"; exit 1; }
CK=$(ls -t $WD/*/*/checkpoints/last.ckpt 2>/dev/null | head -1)
ARGS="--config configs/fusion_local/$CFG.yaml --data.init_args.num_workers 8 --trainer.logger.init_args.save_dir $WD --trainer.default_root_dir $WD
 --model.init_args.plot_on_val false"
if [ -f "$WD/DONE" ]; then echo "training done"; else
  timeout 170m .venv/bin/terratorch fit $ARGS ${CK:+--ckpt_path $CK}
  rc=$?
  [ $rc -eq 0 ] && touch $WD/DONE
  [ $rc -ne 0 ] && { echo "fit exit $rc (resume in the next link)"; exit 3; }
fi
BEST=$(ls $WD/*/*/checkpoints/best-*state_dict*.ckpt 2>/dev/null | head -1)
[ -z "$BEST" ] && BEST=$(ls $WD/*/*/checkpoints/best-*.ckpt | head -1)
echo "eval $BEST"
.venv/bin/python scripts/eval_flood_fused.py --config configs/fusion_local/$CFG.yaml --ckpt-path $BEST --device cuda \
  2>&1 | tail -40
