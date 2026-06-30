"""
Visualization suite for plotting evaluation metrics and error heatmaps.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict


class EvaluationVisualizer:
    """Generates analytical charts and image comparisons."""

    @staticmethod
    def plot_metric_bar_chart(metrics: Dict[str, float], save_path: str) -> None:
        """Plots a generic bar chart for numerical metrics."""
        # Filter out hardware metrics for this plot
        q_metrics = {
            k: v
            for k, v in metrics.items()
            if k in ["PSNR", "SSIM", "LPIPS", "RMSE", "MAE"]
        }

        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=list(q_metrics.keys()), y=list(q_metrics.values()), palette="viridis"
        )
        plt.title("VisionIR Quality Metrics")
        plt.ylabel("Score")

        # Add values on bars
        for i, v in enumerate(q_metrics.values()):
            plt.text(i, v + 0.01, f"{v:.4f}", ha="center", va="bottom")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    @staticmethod
    def generate_error_heatmap(
        pred: torch.Tensor, target: torch.Tensor, save_path: str
    ) -> None:
        """
        Creates a spatial error heatmap based on Absolute Difference.
        Args:
            pred, target: Tensors [C, H, W] in [0, 1].
        """
        pred_np = pred.detach().cpu().numpy().transpose(1, 2, 0)
        target_np = target.detach().cpu().numpy().transpose(1, 2, 0)

        # Compute mean absolute error across color channels
        diff_map = np.mean(np.abs(pred_np - target_np), axis=-1)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            diff_map, cmap="inferno", cbar=True, xticklabels=False, yticklabels=False
        )
        plt.title("Spatial Error Heatmap (Absolute Difference)")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def plot_pipeline_comparison(
        raw_ir: np.ndarray,
        enh_ir: np.ndarray,
        pred_rgb: np.ndarray,
        target_rgb: np.ndarray,
        save_path: str,
    ) -> None:
        """Renders the full VisionIR before/after execution sequence."""
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        axes[0].imshow(raw_ir.squeeze(), cmap="gray")
        axes[0].set_title("1. Original IR")
        axes[0].axis("off")

        axes[1].imshow(enh_ir.squeeze(), cmap="gray")
        axes[1].set_title("2. Real-ESRGAN Enhanced IR")
        axes[1].axis("off")

        axes[2].imshow(pred_rgb)
        axes[2].set_title("3. Pix2PixHD Generated RGB")
        axes[2].axis("off")

        axes[3].imshow(target_rgb)
        axes[3].set_title("4. Ground Truth RGB")
        axes[3].axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
