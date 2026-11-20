cd /scratch/timz/mAnyUp; until grep -q "done train" results/geoidchange/cache.log; do sleep 10; done; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
R="python -W ignore -m exp.geoidchange.run mode=bi ps=16 epochs=6"
for s in 0 1; do
$R name=bi_diff_s$s seed=$s head=diff
$R name=bi_water_s$s seed=$s head=water
$R name=bi_water_fl0_s$s seed=$s head=water fl=0
$R name=bi_water_wl0_s$s seed=$s head=water wl=0
done
