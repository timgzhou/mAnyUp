"""Smoke-test every baseline arm on the round-1 recipe (coarse head, no prior): an untrained
fixed model per patch size stands in for the trained one (same shapes), each arm runs 2 batches
through exp.mistr.train (nothing written to results).

    python -m exp.baselines.smoke --task pastis --patches 16 12
"""
from exp.common import olmo_bootstrap  # noqa: F401
olmo_bootstrap.apply()

import argparse  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from exp.common.tasks import TASKS  # noqa: E402
from exp.mistr import train  # noqa: E402
from manyup.mistr.config import ModelConfig, RunConfig, TrainConfig, apply_overrides  # noqa: E402
from manyup.mistr.model import MiSTR  # noqa: E402

ARMS = {
    "lp_bilinear_sea": "baseline.method=upsample baseline.tokens=seasons baseline.upsampler=bilinear train.head_only=1",
    "lp_anyup_mon": "baseline.method=upsample baseline.tokens=months baseline.upsampler=anyup train.head_only=1",
    "lp_upa_sea": "baseline.method=upsample baseline.tokens=seasons baseline.upsampler=upa train.head_only=1",
    "ft_anyup_sea": "baseline.method=upsample baseline.tokens=seasons baseline.upsampler=anyup",
    "ft_anyup_o4": "baseline.method=upsample baseline.tokens=seasons baseline.upsampler=anyup baseline.out_px=4",
    "pred_bilinear": "baseline.method=upsample baseline.upsampler=bilinear baseline.space=predictions train.epochs=0 train.freeze_model=1",
    "pred_upa": "baseline.method=upsample baseline.upsampler=upa baseline.space=predictions train.epochs=0 train.freeze_model=1",
    "tldr_mon": "baseline.method=tldr baseline.tokens=months train.epochs=0 train.freeze_model=1",
    "apt_sea": "baseline.method=apt baseline.tokens=seasons baseline.keep=0.5",
    "apt_mon": "baseline.method=apt baseline.tokens=months baseline.keep=0.5",
    "apt_lap_sea": "baseline.method=apt baseline.tokens=seasons baseline.keep=0.5 baseline.scorer=laplacian",
    "tldr_ft_mon": "baseline.method=tldr baseline.tokens=months",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--patches", nargs="+", type=int, default=[16, 12])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    a = ap.parse_args()
    bad = []
    for P in a.patches:
        stem = f"smoke_fixed_{a.task}_S{P}"
        torch.manual_seed(0)
        m = MiSTR(TASKS[a.task], ModelConfig(coarse_patch=P))
        torch.save({"model": m.state_dict()}, f"checkpoints/{stem}.pt")
        try:
            for arm in a.arms:
                ov = (f"task={a.task} model.attention=joint model.coarse_patch={P} "
                      f"train.init_from={stem} train.epochs=1 train.limit_batches=2 train.batch_size=8 "
                      f"train.compute_batches=1 " + ARMS[arm]).split()
                if arm.startswith("apt"):
                    ov.append(f"model.window_px={P // 2}")
                try:
                    cfg = apply_overrides(RunConfig(), ov)
                    st = Path(f"checkpoints/{cfg.name()}_smoke_state.pt")
                    st.unlink(missing_ok=True)
                    out = train.run(cfg)
                    st.unlink(missing_ok=True)
                    print(f"SMOKE ok  {a.task} S{P} {arm}: test {out['test']['primary']:.4f} "
                          f"{out['cost']['gmacs']:.2f} GMACs", flush=True)
                except Exception:
                    traceback.print_exc()
                    bad.append(f"{a.task} S{P} {arm}")
                    print(f"SMOKE BAD {a.task} S{P} {arm}", flush=True)
        finally:
            Path(f"checkpoints/{stem}.pt").unlink(missing_ok=True)
    print("SMOKE ALL OK" if not bad else f"SMOKE FAILED: {bad}")


if __name__ == "__main__":
    main()
