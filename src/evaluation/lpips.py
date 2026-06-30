"""
LPIPS (Learned Perceptual Image Patch Similarity) Evaluator.
"""

import torch
import lpips
from src.evaluation.utils import denormalize_tensor


class LPIPSEvaluator:
    """Computes LPIPS distance using pre-trained VGG/AlexNet backbones."""

    def __init__(self, device: torch.device, net: str = "alex"):
        self.device = device
        # lpips model expects inputs scaled to [-1, 1]
        self.metric = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        self.total_score = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Assumes preds and targets are currently in [0, 1].
        """
        preds_scaled = denormalize_tensor(
            preds, current_range="0_1", target_range="-1_1"
        ).to(self.device)
        targets_scaled = denormalize_tensor(
            targets, current_range="0_1", target_range="-1_1"
        ).to(self.device)

        score = self.metric(preds_scaled, targets_scaled)
        self.total_score += score.sum().item()
        self.count += preds.size(0)

    def compute(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total_score / self.count

    def reset(self) -> None:
        self.total_score = 0.0
        self.count = 0
