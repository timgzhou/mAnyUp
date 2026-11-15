# OlmoEarth venv for everything in this repo:  source env_setup/env_olmo.sh
#
# Built fresh on node-local disk, never inside the repo: $SLURM_TMPDIR in a job or salloc
# (private per job, so concurrent jobs never pip-install over each other), else $TMPDIR.
#
# olmoearth-pretrain 0.1.2 ships OlmoEarth v1, v1.1 and v1.2 (see MODEL_SIZE_TO_ID in
# exp/common/config.py); it needs torch 2.9. The [training] extra brings olmo-core, which
# olmoearth_pretrain.evals imports. The two eval modules that still cannot import here are
# stubbed by exp/common/olmo_bootstrap.py. `arrow` provides pyarrow (the cluster ships it
# as a module, not a wheel), which the GeoBench-v2 eval loader imports.
module load python/3.12 scipy-stack opencv libspatialindex proj arrow
export PROJ_DATA=$EBROOTPROJ/share/proj

OLMOEARTH_VERSION=0.1.2
TORCH_VERSION=2.9.1
TORCHVISION_VERSION=0.24.1
# flash-attn: OlmoEarth's varlen attention, the only path that masks missing tokens both
# exactly and at fast-path memory (see manyup/encoders/olmoearth.py).
FLASH_ATTN_VERSION=2.8.3
# Versions in the dir name: a bump builds a fresh venv instead of upgrading one in place.
VENV_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/env_olmo-oe${OLMOEARTH_VERSION}-torch${TORCH_VERSION}-fa${FLASH_ATTN_VERSION}"
# PYTHONNOUSERSITE: pip must not count ~/.local as installed (2026-11-14 22:46 a full OE 0.1.2 +
# torch stack landed there, every fresh venv then skipped the install and failed the check below)
PIP="env PYTHONNOUSERSITE=1 pip install -q --no-warn-conflicts"

virtualenv -q --no-download --system-site-packages "$VENV_DIR"
source "$VENV_DIR/bin/activate"
$PIP --no-index --upgrade pip
$PIP --no-index torch==$TORCH_VERSION torchvision==$TORCHVISION_VERSION pytest   # cluster wheels
$PIP "olmoearth-pretrain[training]==$OLMOEARTH_VERSION" torchmetrics
$PIP --no-index flash_attn==$FLASH_ATTN_VERSION                                 # built for torch 2.9
# A node without network cannot pip-install olmoearth-pretrain into a fresh venv; Python then
# silently imports another copy (~/.local has 0.1.1, 2026-11-13 kn166). Refuse to go on.
if ! python - "$OLMOEARTH_VERSION" "$VENV_DIR" <<'PY' 2>/dev/null
import importlib.metadata as m, sys
import olmoearth_pretrain as o
sys.exit(0 if m.version("olmoearth-pretrain") == sys.argv[1] and o.__file__.startswith(sys.argv[2]) else 1)
PY
then
  echo "env_olmo: olmoearth-pretrain $OLMOEARTH_VERSION is not installed in $VENV_DIR on $(hostname -s) (no network?); not falling back to another copy" >&2
  return 1 2>/dev/null || exit 1
fi
