"""Old code vs this code, bit-exact, IN ONE PROCESS: the reference outputs are recorded by the
code of another checkout (e.g. a worktree at the tag pre-mistr-cleanup), its modules are then
unloaded, and this checkout's exp.mixres.check_reference checks against them.

    python -m exp.mixres.compare_with_tag --ref /scratch/timz/mAnyUp/.worktrees/reference

Why one process: bf16 matmuls land in one of two rounding states per process (cuBLAS kernel
choice; CUBLAS_WORKSPACE_CONFIG does not pin it, 2026-11-13), which flips near-tied window picks.
Within one process the CUDA context and its kernel choices are shared, so any difference left is
the code's. The reference checkout must have exp/mixres/record_reference.py and its own
checkpoints/configs/final (the run configs in its format); both checkouts' checkpoints/reference
must be the same directory.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]


def unload():
    for name in list(sys.modules):
        if name.split(".")[0] in ("exp", "manyup"):
            del sys.modules[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="the reference checkout")
    ap.add_argument("--tasks", nargs="+",
                    default=["pastis", "planteur", "biomassters", "yieldsat_raw"])
    ap.add_argument("--batches", type=int, default=2)
    a = ap.parse_args()
    ref = Path(a.ref).resolve()
    if (ref / "checkpoints" / "reference").resolve() != (HERE / "checkpoints" / "reference").resolve():
        raise SystemExit("the two checkouts must share checkpoints/reference")
    unload()
    sys.path.insert(0, str(ref))
    os.chdir(ref)
    from exp.mixres import record_reference as old             # the reference code
    if not str(Path(old.__file__).resolve()).startswith(str(ref)):
        raise SystemExit(f"imported {old.__file__}, not the reference checkout")
    sys.argv = ["record_reference", "--tasks", *a.tasks, "--batches", str(a.batches)]
    print(f"recording with {ref}", flush=True)
    old.main()
    unload()
    sys.path.remove(str(ref))
    sys.path.insert(0, str(HERE))
    os.chdir(HERE)
    from exp.mixres import check_reference as new
    if not str(Path(new.__file__).resolve()).startswith(str(HERE)):
        raise SystemExit(f"imported {new.__file__}, not this checkout")
    sys.argv = ["check_reference", "--tasks", *a.tasks]
    print(f"checking with {HERE}", flush=True)
    new.main()


if __name__ == "__main__":
    main()
