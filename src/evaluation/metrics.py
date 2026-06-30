"""
Aggregator for all Quality and Fidelity metrics.
"""

import torch
import torch.nn.functional as F
from typing import Dict

from src.evaluation.psnr import PSNREvaluator
from src.evaluation.ssim import SSIMEvaluator
from src.evaluation.lpips import LPIPSEvaluator
from src.evaluation.fid import FIDEvaluator


class QualityMetricsAggregator:
    """Manages the full suite of image quality assessments."""

    def __init__(self, device: torch.device):
        self.device = device
        self.psnr = PSNREvaluator(device)
        self.ssim = SSIMEvaluator(device)
        self.lpips = LPIPSEvaluator(device)
        self.fid = FIDEvaluator(device)

        self.total_rmse = 0.0
        self.total_mae = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Updates all underlying metric accumulators."""
        self.psnr.update(preds, targets)
        self.ssim.update(preds, targets)
        self.lpips.update(preds, targets)
        self.fid.update(preds, targets)

        # Calculate RMSE and MAE
        mse = F.mse_loss(
            preds.to(self.device), targets.to(self.device), reduction="none"
        ).mean(dim=[1, 2, 3])
        mae = F.l1_loss(
            preds.to(self.device), targets.to(self.device), reduction="none"
        ).mean(dim=[1, 2, 3])

        self.total_rmse += torch.sqrt(mse).sum().item()
        self.total_mae += mae.sum().item()
        self.count += preds.size(0)

    def compute(self) -> Dict[str, float]:
        """Calculates final scores for all metrics."""
        return {
            "PSNR": self.psnr.compute(),
            "SSIM": self.ssim.compute(),
            "LPIPS": self.lpips.compute(),
            "FID": self.fid.compute(),
            "RMSE": self.total_rmse / max(1, self.count),
            "MAE": self.total_mae / max(1, self.count),
        }

    def reset(self) -> None:
        """Resets all accumulators."""
        self.psnr.reset()
        self.ssim.reset()
        self.lpips.reset()
        self.fid.reset()
        self.total_rmse = 0.0
        self.total_mae = 0.0
        self.count = 0
