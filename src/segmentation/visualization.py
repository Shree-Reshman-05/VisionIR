"""
Visualization utilities for segmentation masks and evaluation analysis.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Optional
from .utils import CLASS_NAMES, CLASS_COLORS, mask_to_rgb


class SegmentationVisualizer:
    """Handles generation of visual evaluation artifacts."""

    @staticmethod
    def plot_comparison(
        image: np.ndarray,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plots Image, Ground Truth, and Prediction side-by-side.
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Handle multi-band image display (using first 3 bands or grayscale)
        if image.shape[0] >= 3:
            disp_img = np.transpose(image[:3, :, :], (1, 2, 0))
            # Basic normalization for visualization
            disp_img = (disp_img - disp_img.min()) / (
                disp_img.max() - disp_img.min() + 1e-8
            )
        else:
            disp_img = image[0]

        axes[0].imshow(disp_img, cmap="gray" if image.shape[0] < 3 else None)
        axes[0].set_title("Input Image")
        axes[0].axis("off")

        axes[1].imshow(mask_to_rgb(ground_truth))
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(mask_to_rgb(prediction))
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_confusion_matrix(
        conf_matrix: np.ndarray, save_path: Optional[str] = None
    ) -> None:
        """
        Plots a normalized confusion matrix heatmap.
        """
        plt.figure(figsize=(8, 6))
        # Normalize over true rows
        row_sums = conf_matrix.sum(axis=1, keepdims=True)
        norm_cm = conf_matrix / (row_sums + 1e-10)

        labels = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]
        sns.heatmap(
            norm_cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
        )

        plt.title("Normalized Confusion Matrix")
        plt.ylabel("True Class")
        plt.xlabel("Predicted Class")

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
        else:
            plt.show()

    @staticmethod
    def create_legend(save_path: Optional[str] = None) -> None:
        """Generates a standalone legend image for the classes."""
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.axis("off")

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=np.array(color) / 255.0)
            for _, color in CLASS_COLORS.items()
        ]
        labels = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]

        ax.legend(handles, labels, loc="center", frameon=False, fontsize=12)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
