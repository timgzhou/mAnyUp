"""Build the stored composites of manyup.mistr.cache (train.gpu_data reads them afterwards).

    python -m exp.mistr.build_cache --tasks pastis planteur yieldsat_raw [--splits train val test]
"""
from exp.common import olmo_bootstrap  # noqa: F401
import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from manyup.mistr import cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.environ["MISTR_NO_CACHE"] = "1"          # (build from the live loader)
    for t in a.tasks:
        for s in a.splits:
            t0 = time.time()
            d = cache.build(TASKS[t], s, num_workers=a.workers)
            gb = sum(f.stat().st_size for f in d.glob("*.npy")) / 1e9
            print(f"{t}/{s}: {d} {gb:.1f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
