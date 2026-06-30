"""
Custom Loss functions for semantic segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """Dice loss for semantic segmentation."""

    def __init__(self, smooth: float = 1.0, ignore_index: int = 255) -> None:
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        targets_one_hot = (
            F.one_hot(
                targets.clamp(min=0, max=num_classes - 1), num_classes=num_classes
            )
            .permute(0, 3, 1, 2)
            .float()
        )

        # Mask out ignore index
        mask = (targets != self.ignore_index).unsqueeze(1).float()
        probs = probs * mask
        targets_one_hot = targets_one_hot * mask

        intersection = torch.sum(probs * targets_one_hot, dim=(2, 3))
        cardinality = torch.sum(probs + targets_one_hot, dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - torch.mean(dice)


class FocalLoss(nn.Module):
    """Focal Loss for handling severe class imbalances."""

    def __init__(
        self, alpha: float = 1.0, gamma: float = 2.0, ignore_index: int = 255
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class CombinedSegmentationLoss(nn.Module):
    """
    Combined Cross-Entropy, Focal, and Dice Loss for robust training.
    """

    def __init__(
        self,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        weight_focal: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.weight_focal = weight_focal

        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.focal = FocalLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = 0.0

        if self.weight_ce > 0:
            loss += self.weight_ce * self.ce(logits, targets)
        if self.weight_dice > 0:
            loss += self.weight_dice * self.dice(logits, targets)
        if self.weight_focal > 0:
            loss += self.weight_focal * self.focal(logits, targets)

        return loss
