cd /scratch/timz/mAnyUp; until grep -q "done train" results/geoidchange/cache.log; do sleep 10; done; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
Z="python -W ignore -m exp.geoidchange.mixzoom pool=min eval_n=1500"
for s in 0 1; do
$Z name=zC_both_s$s seed=$s head=both ref=prev
$Z name=zC_both_dobj_s$s seed=$s head=both ref=prev dobj=1
done
