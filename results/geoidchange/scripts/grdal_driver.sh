cd /scratch/timz/mAnyUp; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
L=results/geoidchange
python -u -m exp.geoidchange.cache > $L/cache.log 2>&1
python -W ignore -u -m exp.geoidchange.align > $L/align.log 2>&1
bash $L/scripts/grdal_s0.sh > $L/grdal_s0.raw 2>&1 &
bash $L/scripts/grdal_s1.sh > $L/grdal_s1.raw 2>&1 &
wait
