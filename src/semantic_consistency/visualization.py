"""
Visualization utilities to render semantic divergence and hallucinations.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

# Safe reuse or re-declaration of color map to avoid cross-module coupling issues
# if not directly accessible, though ideally imported from segmentation.utils.
from src.segmentation.utils import mask_to_rgb


class SemanticVisualizer:
    """Generates visual comparison reports to interpret hallucination errors."""

    @staticmethod
    def generate_difference_heatmap(
        mask_orig: np.ndarray, mask_pred: np.ndarray, save_path: Optional[str] = None
    ) -> None:
        """
        Renders a heatmap identifying preserved areas (white) and hallucinations/mismatches (red).
        """
        h, w = mask_orig.shape
        heatmap = np.zeros((h, w, 3), dtype=np.uint8)

        # Matches are white
        match = mask_orig == mask_pred
        heatmap[match] = [255, 255, 255]

        # Mismatches (Hallucinations) are bold red
        mismatch = mask_orig != mask_pred
        heatmap[mismatch] = [255, 0, 0]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(mask_to_rgb(mask_orig))
        axes[0].set_title("Original Layout Request")
        axes[0].axis("off")

        axes[1].imshow(mask_to_rgb(mask_pred))
        axes[1].set_title("Generated Layout Interpretation")
        axes[1].axis("off")

        axes[2].imshow(heatmap)
        axes[2].set_title("Semantic Difference Heatmap (Red=Error)")
        axes[2].axis("off")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            plt.close()
        else:
            plt.show()

    @staticmethod
    def generate_semantic_report(epoch: int, metrics: dict, save_dir: str) -> None:
        """Saves a text report of current semantic preservation metrics."""
        os.makedirs(save_dir, exist_ok=True)
        report_path = os.path.join(save_dir, f"semantic_report_epoch_{epoch}.txt")

        with open(report_path, "w") as f:
            f.write(f"=== Semantic Consistency Report: Epoch {epoch} ===\n")
            for key, val in metrics.items():
                f.write(f"{key}: {val:.4f}\n")
