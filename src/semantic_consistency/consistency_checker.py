"""
Evaluator for analyzing discrete semantic divergence between masks.
"""

import torch
from typing import Dict


class SemanticConsistencyChecker:
    """
    Provides deterministic Boolean difference mapping between the source
    semantic mask and the mask predicted from the generated RGB image.
    """

    def __init__(self, num_classes: int = 6, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def generate_difference_maps(
        self, mask_orig: torch.Tensor, mask_pred: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Computes various deviation masks between the original target and prediction.

        Args:
            mask_orig (torch.Tensor): Ground truth/Input mask [B, H, W].
            mask_pred (torch.Tensor): Predicted mask from generated image [B, H, W].

        Returns:
            Dict[str, torch.Tensor]: Dictionary containing boolean tensors for differences.
        """
        valid_pixels = mask_orig != self.ignore_index

        # Where the prediction matches the original layout perfectly
        preserved = (mask_orig == mask_pred) & valid_pixels

        # Where the prediction differs from the original layout
        mismatch = (mask_orig != mask_pred) & valid_pixels

        # Hallucinations: We define a hallucination loosely as any pixel where the model
        # predicted an active object (classes 1-5) but the original mask was background (e.g. bare land / water).
        # Adjust logic depending on strict definitions, here we use mismatch as baseline hallucination.
        hallucinated = mismatch.clone()

        return {
            "preserved": preserved,
            "mismatch": mismatch,
            "hallucinated": hallucinated,
            "valid_mask": valid_pixels,
        }
