cd /scratch/timz/mAnyUp; until grep -q "done train" results/geoidchange/cache.log; do sleep 10; done; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
Z="python -W ignore -m exp.geoidchange.mixzoom pool=min eval_n=1500"
for s in 0 1; do
$Z name=zB_diff_s$s seed=$s head=diff
$Z name=zB_wprev_s$s seed=$s head=water ref=prev
$Z name=zB_whist_s$s seed=$s head=water ref=hist
$Z name=zB_whist_dobj_s$s seed=$s head=water ref=hist dobj=1
$Z name=zB_diff_dobj_s$s seed=$s head=diff dobj=1
done
