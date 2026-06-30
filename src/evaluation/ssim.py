"""
SSIM (Structural Similarity Index Measure) Evaluator.
"""

import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure


class SSIMEvaluator:
    """Computes SSIM between generated and ground truth images."""

    def __init__(self, device: torch.device):
        self.device = device
        # Expects inputs in [0.0, 1.0] range
        self.metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self.metric.update(preds.to(self.device), targets.to(self.device))

    def compute(self) -> float:
        return self.metric.compute().item()

    def reset(self) -> None:
        self.metric.reset()
