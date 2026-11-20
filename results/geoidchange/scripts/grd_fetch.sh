cd /scratch/timz/mAnyUp; source env_setup/env_olmo.sh >/dev/null 2>&1; export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
python -W ignore -u -m exp.geoidflood.cdse_grd fetch --splits val test --max_pu 12000 --max_requests 20000 --workers 4
