cd /scratch/timz/mAnyUp; until grep -q "done train" results/geoidchange/cache.log; do sleep 10; done; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
Z="python -W ignore -m exp.geoidchange.mixzoom pool=min eval_n=1500"
for s in 3 4; do
$Z name=zT_both_s$s seed=$s head=both ref=prev split=test
$Z name=zT_diff_s$s seed=$s head=diff split=test
done
