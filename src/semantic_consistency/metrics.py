"""
Metrics tracker for quantifying semantic hallucination and preservation.
"""

import torch
import numpy as np
from typing import Dict


class SemanticConsistencyMetrics:
    """Calculates object preservation and hallucination percentages over an epoch."""

    def __init__(self, num_classes: int = 6, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        """Clears the accumulated confusion matrix."""
        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(self, mask_orig: torch.Tensor, mask_pred: torch.Tensor) -> None:
        """Updates internal state based on batch results."""
        orig = mask_orig.detach().cpu().numpy().flatten()
        pred = mask_pred.detach().cpu().numpy().flatten()

        valid = orig != self.ignore_index
        orig = orig[valid]
        pred = pred[valid]

        # Bincount to map 2D coordinates to 1D flat array for fast accumulation
        indices = self.num_classes * orig + pred
        mat = np.bincount(indices, minlength=self.num_classes**2)
        mat = mat.reshape((self.num_classes, self.num_classes))

        self.confusion_matrix += mat

    def compute(self) -> Dict[str, float]:
        """Returns standard metrics plus custom hallucination statistics."""
        cm = self.confusion_matrix.astype(np.float64)

        true_pos = np.diag(cm)
        total_pixels = cm.sum() + 1e-10
        col_sums = cm.sum(axis=0)
        row_sums = cm.sum(axis=1)

        # Pixel Accuracy (Global Preservation)
        pixel_acc = true_pos.sum() / total_pixels

        # Intersection over Union
        union = row_sums + col_sums - true_pos
        iou = true_pos / (union + 1e-10)
        mean_iou = np.nanmean(iou)

        # Object Preservation % (Recall)
        preservation = true_pos / (row_sums + 1e-10)
        mean_preservation = np.nanmean(preservation)

        # Hallucination % (Total false positives over total predicted pixels)
        # Ratio of pixels assigned to a class that shouldn't be there.
        false_positives = col_sums - true_pos
        hallucination_rate = false_positives / (col_sums + 1e-10)
        mean_hallucination = np.nanmean(hallucination_rate)

        # Missing Object % (Total false negatives)
        false_negatives = row_sums - true_pos
        missing_rate = false_negatives / (row_sums + 1e-10)
        mean_missing = np.nanmean(missing_rate)

        return {
            "Semantic_mIoU": float(mean_iou),
            "Pixel_Accuracy": float(pixel_acc),
            "Object_Preservation_%": float(mean_preservation * 100),
            "Hallucination_%": float(mean_hallucination * 100),
            "Missing_Object_%": float(mean_missing * 100),
        }
