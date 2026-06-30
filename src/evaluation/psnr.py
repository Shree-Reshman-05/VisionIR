"""
PSNR (Peak Signal-to-Noise Ratio) Evaluator.
"""

import torch
from torchmetrics.image import PeakSignalNoiseRatio


class PSNREvaluator:
    """Computes PSNR between generated and ground truth images."""

    def __init__(self, device: torch.device):
        self.device = device
        # Expects inputs in [0.0, 1.0] range
        self.metric = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Accumulates batch metrics.
        Args:
            preds: Tensor in [0, 1]
            targets: Tensor in [0, 1]
        """
        self.metric.update(preds.to(self.device), targets.to(self.device))

    def compute(self) -> float:
        """Returns the accumulated PSNR score."""
        return self.metric.compute().item()

    def reset(self) -> None:
        self.metric.reset()
