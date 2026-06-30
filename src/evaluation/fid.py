"""
FID (Fréchet Inception Distance) Evaluator.
"""

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from src.evaluation.utils import denormalize_tensor


class FIDEvaluator:
    """Computes FID between datasets of real and fake images."""

    def __init__(self, device: torch.device, feature: int = 2048):
        self.device = device
        # FID expects uint8 inputs in [0, 255]
        self.metric = FrechetInceptionDistance(feature=feature, normalize=False).to(
            self.device
        )

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Assumes preds and targets are currently in [0, 1].
        """
        preds_uint8 = denormalize_tensor(
            preds, current_range="0_1", target_range="0_255"
        ).to(self.device)
        targets_uint8 = denormalize_tensor(
            targets, current_range="0_1", target_range="0_255"
        ).to(self.device)

        self.metric.update(targets_uint8, real=True)
        self.metric.update(preds_uint8, real=False)

    def compute(self) -> float:
        return self.metric.compute().item()

    def reset(self) -> None:
        self.metric.reset()
