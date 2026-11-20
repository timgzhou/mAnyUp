cd /scratch/timz/mAnyUp; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
R="python -W ignore -m exp.geoidchange.seqseg seed=0 epochs=6"
$R name=prev_K0 pos=prev
$R name=pre_K0 pos=preev
$R name=pre_K3_mean pos=preev ctx=3 ref=mean
$R name=pre_K3_last pos=preev ctx=3 ref=prev
$R name=pre_comp4 pos=preev comp=4
$R name=pre_K7_mean pos=preev ctx=7 ref=mean
$R name=pre_K15_mean pos=preev ctx=15 ref=mean bs=32
