"""
Visualization utilities for color translation quality analysis.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


class ColorizationVisualizer:
    """Handles generating and saving multi-panel comparison grids."""

    @staticmethod
    def create_comparison_grid(
        raw_ir: np.ndarray,
        enhanced_ir: np.ndarray,
        semantic_mask: np.ndarray,
        generated_rgb: np.ndarray,
        ground_truth_rgb: np.ndarray,
        save_path: str,
    ) -> None:
        """
        Generates a 5-panel quality comparison plot.
        Expects images as numpy arrays, scaled to standard display intervals.
        """
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))

        # Raw IR (assumed 1 Ch / grayscale)
        axes[0].imshow(raw_ir.squeeze(), cmap="gray")
        axes[0].set_title("1. Raw Infrared")
        axes[0].axis("off")

        # Enhanced IR (from Real-ESRGAN output)
        axes[1].imshow(enhanced_ir.squeeze(), cmap="gray")
        axes[1].set_title("2. Enhanced IR")
        axes[1].axis("off")

        # Semantic Mask (from SegFormer output)
        axes[2].imshow(semantic_mask)
        axes[2].set_title("3. SegFormer Mask")
        axes[2].axis("off")

        # Generated RGB (from Pix2PixHD output)
        axes[3].imshow(generated_rgb)
        axes[3].set_title("4. Synthesized RGB")
        axes[3].axis("off")

        # Ground Truth RGB
        axes[4].imshow(ground_truth_rgb)
        axes[4].set_title("5. Target Ground Truth")
        axes[4].axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    @staticmethod
    def save_loss_curves(metrics_history: dict, target_dir: str) -> None:
        """Saves execution history profiles to track training convergence."""
        plt.figure(figsize=(10, 5))
        plt.plot(metrics_history.get("gen_loss", []), label="Generator Loss")
        plt.plot(metrics_history.get("disc_loss", []), label="Discriminator Loss")
        plt.title("Pix2PixHD Execution Signatures")
        plt.xlabel("Epochs")
        plt.ylabel("Loss Value")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(target_dir, "loss_curves.png"))
        plt.close()
