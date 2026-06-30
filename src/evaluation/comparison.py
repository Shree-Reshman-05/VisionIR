"""
Logic to execute end-to-end visual comparisons.
"""

import os
import torch
import numpy as np
from typing import Callable
from src.evaluation.visualization import EvaluationVisualizer


class PipelineComparator:
    """Extracts samples and generates comparative visualization grids."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_visual_samples(
        self,
        dataloader: torch.utils.data.DataLoader,
        forward_pipeline: Callable,
        num_samples: int = 5,
    ) -> None:
        """
        Runs the model pipeline on a subset of data and saves visual grids.

        Args:
            dataloader: Validation or Test dataloader.
            forward_pipeline: A callable function/method that takes a batch
                              and returns (enh_ir, pred_rgb).
            num_samples: Number of image grids to save.
        """
        samples_processed = 0

        for batch_idx, batch in enumerate(dataloader):
            if samples_processed >= num_samples:
                break

            raw_ir = batch[
                "lr"
            ]  # Low-res/Raw IR based on project dataloader convention
            target_rgb = batch["target_rgb"]

            with torch.no_grad():
                enh_ir, pred_rgb = forward_pipeline(batch)

            # Convert first image in batch to numpy for visualization
            raw_ir_np = raw_ir[0].cpu().numpy().transpose(1, 2, 0)
            enh_ir_np = enh_ir[0].cpu().numpy().transpose(1, 2, 0)
            pred_rgb_np = pred_rgb[0].cpu().numpy().transpose(1, 2, 0)
            target_rgb_np = target_rgb[0].cpu().numpy().transpose(1, 2, 0)

            # Clamp to valid range
            pred_rgb_np = np.clip(pred_rgb_np, 0.0, 1.0)

            # 1. Pipeline Comparison Grid
            grid_path = os.path.join(
                self.output_dir, f"comparison_grid_{samples_processed}.png"
            )
            EvaluationVisualizer.plot_pipeline_comparison(
                raw_ir_np, enh_ir_np, pred_rgb_np, target_rgb_np, grid_path
            )

            # 2. Error Heatmap
            heatmap_path = os.path.join(
                self.output_dir, f"error_heatmap_{samples_processed}.png"
            )
            EvaluationVisualizer.generate_error_heatmap(
                pred_rgb[0], target_rgb[0], heatmap_path
            )

            samples_processed += 1
