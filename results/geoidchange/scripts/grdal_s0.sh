cd /scratch/timz/mAnyUp; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
R="python -W ignore -m exp.geoidchange.seqseg seed=0 epochs=6 pos=preev align=1 geoid=1 ref=mean"
$R name=grd_pair_alhist16 ctx=15 bs=32
$R name=grd_pair_alhist8 ctx=7
