cd /scratch/timz/mAnyUp; until grep -q "done train" results/geoidchange/cache.log; do sleep 10; done; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
for s in 0 1; do for sel in entropy random var wunc featdiff dbdrop oracle; do
python -W ignore -m exp.geoidchange.mixbi name=mbw_${sel}_s$s head=water sel=$sel q=0.25 crop=8 seed=$s
done; done
