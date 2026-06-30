"""
Segmentation metrics computation based on confusion matrix aggregation.
"""

import torch
import numpy as np
from typing import Dict


class SegmentationMetrics:
    """Tracks and calculates metrics for multi-class semantic segmentation."""

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.confusion_matrix = torch.zeros(
            (num_classes, num_classes), dtype=torch.int64, device=device
        )

    def reset(self) -> None:
        """Resets the confusion matrix."""
        self.confusion_matrix.zero_()

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Updates the confusion matrix based on batch predictions.

        Args:
            preds (torch.Tensor): Predicted class indices [B, H, W].
            targets (torch.Tensor): Ground truth labels [B, H, W].
        """
        mask = targets != self.ignore_index
        preds = preds[mask]
        targets = targets[mask]

        # Flatten and compute linear indices for 1D bincount
        indices = self.num_classes * targets + preds
        batch_conf_mat = torch.bincount(indices, minlength=self.num_classes**2)
        batch_conf_mat = batch_conf_mat.reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += batch_conf_mat

    def compute(self) -> Dict[str, float]:
        """
        Computes all standard segmentation metrics.

        Returns:
            Dict[str, float]: Contains mIoU, PixelAccuracy, mAcc, Precision, Recall, F1.
        """
        conf_mat = self.confusion_matrix.float()

        true_positives = torch.diag(conf_mat)
        false_positives = conf_mat.sum(dim=0) - true_positives
        false_negatives = conf_mat.sum(dim=1) - true_positives

        # Pixel Accuracy
        pixel_acc = true_positives.sum() / (conf_mat.sum() + 1e-10)

        # Mean Accuracy (per class)
        class_acc = true_positives / (conf_mat.sum(dim=1) + 1e-10)
        mean_acc = class_acc.mean()

        # Intersection over Union (IoU)
        union = true_positives + false_positives + false_negatives
        iou = true_positives / (union + 1e-10)
        miou = iou.mean()

        # Precision, Recall, F1
        precision = true_positives / (true_positives + false_positives + 1e-10)
        recall = true_positives / (true_positives + false_negatives + 1e-10)
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)

        return {
            "mIoU": miou.item(),
            "PixelAccuracy": pixel_acc.item(),
            "mAccuracy": mean_acc.item(),
            "mPrecision": precision.mean().item(),
            "mRecall": recall.mean().item(),
            "mF1": f1_score.mean().item(),
        }

    def get_confusion_matrix_cpu(self) -> np.ndarray:
        """Returns the current confusion matrix as a numpy array."""
        return self.confusion_matrix.cpu().numpy()
