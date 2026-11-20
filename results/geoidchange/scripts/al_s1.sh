cd /scratch/timz/mAnyUp; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
R="python -W ignore -m exp.geoidchange.seqseg seed=1 epochs=6 pos=preev align=1"
$R name=al_pre_K0
$R name=al_pre_K15_mean ctx=15 ref=mean bs=32
$R name=al_pre_K7_mean ctx=7 ref=mean
