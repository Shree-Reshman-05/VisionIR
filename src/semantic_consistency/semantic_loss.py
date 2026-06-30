"""
Differentiable loss functions to guide the colorization generator 
using gradients from the fixed SegFormer network.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.semantic_consistency.utils import (
    create_one_hot,
    extract_differentiable_boundaries,
)


class CompositeSemanticLoss(nn.Module):
    """
    Aggregates pixel-wise, structural, and boundary constraints to enforce
    strict semantic preservation in the generator.
    """

    def __init__(
        self,
        num_classes: int = 6,
        w_ce: float = 1.0,
        w_dice: float = 1.0,
        w_boundary: float = 2.0,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.w_ce = w_ce
        self.w_dice = w_dice
        self.w_boundary = w_boundary
        self.ignore_index = ignore_index

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def compute_dice_loss(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Computes Dice Loss between probabilities and target layout."""
        probs = F.softmax(logits, dim=1)
        targets_one_hot = create_one_hot(targets, self.num_classes)

        # Mask out ignored indices
        valid_mask = (targets != self.ignore_index).unsqueeze(1).float()
        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        intersection = torch.sum(probs * targets_one_hot, dim=(2, 3))
        cardinality = torch.sum(probs + targets_one_hot, dim=(2, 3))

        dice = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
        return 1.0 - torch.mean(dice)

    def compute_boundary_loss(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Penalizes structural deformations at object edges."""
        probs = F.softmax(logits, dim=1)
        targets_one_hot = create_one_hot(targets, self.num_classes)

        pred_boundaries = extract_differentiable_boundaries(probs)
        target_boundaries = extract_differentiable_boundaries(targets_one_hot)

        # Mean Absolute Error between boundary maps
        return F.l1_loss(pred_boundaries, target_boundaries)

    def forward(
        self, logits_pred: torch.Tensor, mask_orig: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates total semantic consistency loss.

        Args:
            logits_pred (torch.Tensor): Logits from SegFormer [B, C, H, W].
            mask_orig (torch.Tensor): The original target mask fed to the generator [B, H, W].

        Returns:
            torch.Tensor: Weighted composite loss.
        """
        loss = 0.0

        if self.w_ce > 0:
            loss += self.w_ce * self.ce_loss(logits_pred, mask_orig)

        if self.w_dice > 0:
            loss += self.w_dice * self.compute_dice_loss(logits_pred, mask_orig)

        if self.w_boundary > 0:
            loss += self.w_boundary * self.compute_boundary_loss(logits_pred, mask_orig)

        return loss
