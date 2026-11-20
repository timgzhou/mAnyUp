cd /scratch/timz/mAnyUp; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
R="python -W ignore -m exp.geoidchange.seqseg seed=1 epochs=6 pos=preev"
$R name=grd_pair geoid=1 ctx=-1
$R name=grd_pair_hist8 geoid=1 ctx=7 ref=mean
$R name=grd_post_hist8 geoid=2 ctx=7 ref=mean
$R name=grd_pair_hist16 geoid=1 ctx=15 ref=mean bs=32
