cd /scratch/timz/mAnyUp; until grep -q "done train" results/geoidchange/cache.log; do sleep 10; done; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
C=results/geoidchange/ckpt
for sel in entropy random oracle; do
python -W ignore -m exp.geoidchange.mixbi name=insp_$sel head=water sel=$sel q=0.25 crop=8 seed=0 ckpt=$C/water_$sel.pt
done
python -W ignore -m exp.geoidchange.inspect_selectors entropy=$C/water_entropy.pt random=$C/water_random.pt oracle=$C/water_oracle.pt
