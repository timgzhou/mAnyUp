"""Per-dataset task specs for the frozen Tessera pipeline (embed / pooltune / head).

    pastis       19-class segmentation, void 19 ignored; SegMeter mIoU; uncertainty = entropy
    biomassters  AGBM regression (t/ha), standardized as exp.common.tasks.Biomassters; the
                 head predicts (mean, log-variance): mean by MSE (exactly the usual loss), the
                 log-variance by Gaussian NLL with the mean detached, so it never changes the
                 mean; RegMeter RMSE; uncertainty = predicted log-variance (the per-pixel
                 uncertainty the fractional window budgets read; OlmoEarth MiSTR used the
                 variance of its season tokens' predictions instead, which Tessera lacks)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.common.paths import FEATURES

ROOT = FEATURES / "tessera"
RESULTS = Path(__file__).resolve().parents[2] / "results" / "tessera"


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str                   # classification | regression
    n_out: int

    @property
    def out(self) -> Path:      # caches (PASTIS kept at the root for the runs made before)
        return ROOT if self.name == "pastis" else ROOT / self.name

    @property
    def higher_is_better(self) -> bool:
        return self.kind == "classification"

    def csv(self, head: str) -> Path:
        return RESULTS / (f"{self.name}_frozen" + ("" if head == "unet" else f"_{head}") + ".csv")

    def target(self, y: torch.Tensor) -> torch.Tensor:
        if self.kind == "classification":
            return y.long()
        from exp.common.tasks import AGBM_MEAN, AGBM_STD
        return (y.float() - AGBM_MEAN) / AGBM_STD

    def labelled(self, y: torch.Tensor) -> torch.Tensor:
        return y != 19 if self.kind == "classification" else torch.isfinite(y)

    def loss(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """out (B, n_out, ...) , y (B, ...) as returned by target()."""
        if self.kind == "classification":
            return F.cross_entropy(out.float(), y, ignore_index=19)
        mu, lv = out[:, 0].float(), out[:, 1].float().clamp(-10, 10)
        nll = 0.5 * (lv + (y - mu.detach()) ** 2 * torch.exp(-lv))
        return F.mse_loss(mu, y) + nll.mean()

    def meter(self, boundary_px: int = 0):
        if self.kind == "classification":
            from exp.common.metrics import SegMeter
            from manyup.data.datasets.pastis import CLASS_NAMES
            return SegMeter(19, CLASS_NAMES[:19], ignore_label=19, boundary_px=boundary_px)
        from exp.common.metrics import RegMeter
        from exp.common.tasks import AGBM_STD
        return RegMeter(AGBM_STD)

    @property
    def metric(self) -> str:
        return "miou" if self.kind == "classification" else "rmse"

    def uncertainty(self, out: torch.Tensor) -> torch.Tensor:
        if self.kind == "classification":
            p = out.float().softmax(1)
            return -(p * p.clamp(min=1e-8).log()).sum(1)
        return out[:, 1].float()


SPECS = {"pastis": Spec("pastis", "classification", 19), "biomassters": Spec("biomassters", "regression", 2)}
