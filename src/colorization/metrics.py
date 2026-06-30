"""
Evaluation metrics pipeline for Pix2PixHD output evaluation.
"""

import torch
import time
import math
import torch.nn.functional as F
from typing import Dict, Any


class ColorizationMetricsTracker:
    """Tracks and calculates standard color reproduction and architectural structural fidelity metrics."""

    @staticmethod
    def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
        # Assumes inputs reside scaled within domain intervals of [-1, 1]
        mse = F.mse_loss((img1 + 1.0) * 0.5, (img2 + 1.0) * 0.5)
        if mse == 0:
            return float("inf")
        return 20 * math.log10(1.0 / math.sqrt(mse.item()))

    @staticmethod
    def calculate_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
        # Simplified structural metric computation over standardized batches
        x = (img1 + 1.0) * 0.5
        y = (img2 + 1.0) * 0.5

        mu_x = x.mean(dim=[2, 3])
        mu_y = y.mean(dim=[2, 3])
        var_x = x.var(dim=[2, 3])
        var_y = y.var(dim=[2, 3])
        cov_xy = torch.mean(
            (x - mu_x.unsqueeze(-1).unsqueeze(-1))
            * (y - mu_y.unsqueeze(-1).unsqueeze(-1)),
            dim=[2, 3],
        )

        c1 = 0.01**2
        c2 = 0.03**2

        ssim_val = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
            (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
        )
        return ssim_val.mean().item()

    @staticmethod
    def evaluate_batch(
        syn: torch.Tensor, tgt: torch.Tensor, start_time: float
    ) -> Dict[str, Any]:
        elapsed = time.time() - start_time
        return {
            "PSNR": ColorizationMetricsTracker.calculate_psnr(syn, tgt),
            "SSIM": ColorizationMetricsTracker.calculate_ssim(syn, tgt),
            "InferenceTimeMs": (elapsed / syn.size(0)) * 1000.0,
        }
