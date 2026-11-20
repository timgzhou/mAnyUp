"""Index the released DailyWildfireCAN 3-day archives without storing them: stream each tar
(from a local path or straight from Hugging Face) and keep, per sample, its file name, tile
centre, start date, day-of-year positions, S2 ages and target size. Used to recover the
test_medium / test_hard fire IDs (not in the released split file) and to check that our
rebuilt index (exp.wildfire.data.build_index) yields the same samples.

    python -m exp.wildfire.released_index test_medium test_hard
"""
import io
import json
import sys
import tarfile

import numpy as np
import requests
from huggingface_hub import hf_hub_url

from exp.wildfire.data import ROOT

REPO = "DailyWildfireCAN/DailyWildfireCAN"


def index_tar(fileobj) -> list[dict]:
    rows = []
    with tarfile.open(fileobj=fileobj, mode="r|") as t:
        for m in t:
            if not m.name.endswith(".npz"):
                continue
            s = np.load(io.BytesIO(t.extractfile(m).read()))
            rows.append(dict(name=m.name, coords=s["coords"].tolist(), fire_date=s["fire_date"].tolist(),
                             positions=s["positions"].tolist(), delta_t=s["delta_t"].tolist(),
                             y_sum=int(s["y"].sum())))
            if len(rows) % 1000 == 0:
                print(len(rows), flush=True)
    return rows


def main(splits):
    for split in splits:
        local = ROOT / "multi_temporal_samples" / f"{split}.tar"
        if local.exists():
            rows = index_tar(open(local, "rb"))
        else:
            url = hf_hub_url(REPO, f"multi_temporal_samples/{split}.tar", repo_type="dataset")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                r.raw.decode_content = True
                rows = index_tar(r.raw)
        out = ROOT / f"released_index_{split}.json"
        json.dump(rows, open(out, "w"))
        print(split, len(rows), "samples ->", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
