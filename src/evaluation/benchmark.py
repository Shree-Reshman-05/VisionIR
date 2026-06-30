"""
Master Benchmark Orchestrator for the VisionIR Framework.
"""

import os
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

from src.utils.logger import get_logger
from src.semantic_consistency.metrics import SemanticConsistencyMetrics
from src.evaluation.metrics import QualityMetricsAggregator
from src.evaluation.inference_time import PerformanceTracker
from src.evaluation.report_generator import ReportGenerator
from src.evaluation.comparison import PipelineComparator
from src.evaluation.visualization import EvaluationVisualizer


class VisionIRBenchmark:
    """
    Executes the full end-to-end evaluation benchmark.
    Combines Image Quality, Computational Performance, and Semantic Fidelity.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        full_pipeline_model: torch.nn.Module,
        test_loader: DataLoader,
        device: torch.device,
    ):
        """
        Args:
            full_pipeline_model: A wrapper module that takes (raw_ir) and returns
                                 (enhanced_ir, generated_rgb, original_mask, predicted_mask).
        """
        self.config = config
        self.device = device
        self.logger = get_logger("VisionIRBenchmark")
        self.test_loader = test_loader
        self.pipeline = full_pipeline_model.to(self.device).eval()

        # Initialize Evaluators
        self.quality_tracker = QualityMetricsAggregator(self.device)
        self.perf_tracker = PerformanceTracker(self.device)

        # Reuse existing Semantic Consistency Metrics from Semantic Module
        self.semantic_tracker = SemanticConsistencyMetrics(num_classes=6)

        # Outputs
        self.output_dir = config.get("eval_output_dir", "./evaluation_results")
        self.report_gen = ReportGenerator(self.output_dir)
        self.comparator = PipelineComparator(os.path.join(self.output_dir, "visuals"))

    def run_benchmark(self) -> Dict[str, float]:
        self.logger.info("Starting comprehensive VisionIR Benchmark...")
        self.quality_tracker.reset()
        self.perf_tracker.reset()
        self.semantic_tracker.reset()

        for batch_idx, batch in enumerate(self.test_loader):
            raw_ir = batch["lr"].to(self.device)
            target_rgb = batch["target_rgb"].to(self.device)
            target_mask = batch["mask"].to(self.device)  # Ground truth semantics

            batch_size = raw_ir.size(0)

            self.perf_tracker.start_timer()

            # Forward pass through the entire integrated pipeline
            with torch.no_grad():
                # Assumes pipeline encapsulates:
                # Enhance(IR) -> SegFormer(Enh_IR) -> Pix2PixHD(Enh_IR, Mask) -> SegFormer(RGB)
                enh_ir, pred_rgb, pred_mask = self.pipeline(raw_ir)

            self.perf_tracker.stop_timer(batch_size)

            # Update Quality Metrics (PSNR, SSIM, FID, LPIPS)
            # Ensure predictions are clamped to [0, 1] as expected by evaluator
            pred_rgb_clamped = torch.clamp(pred_rgb, 0.0, 1.0)
            self.quality_tracker.update(pred_rgb_clamped, target_rgb)

            # Update Semantic Consistency Metrics (Hallucination, Preservation)
            self.semantic_tracker.update(target_mask, pred_mask)

            if batch_idx % 10 == 0:
                self.logger.info(f"Processed batch {batch_idx}/{len(self.test_loader)}")

        # 1. Compile Final Metrics
        self.logger.info("Computing final aggregate metrics...")
        final_metrics = {}
        final_metrics.update(self.quality_tracker.compute())
        final_metrics.update(self.perf_tracker.compute())
        final_metrics.update(self.semantic_tracker.compute())

        # 2. Generate Reports
        self.logger.info("Generating reports...")
        report_paths = self.report_gen.generate_all(final_metrics)
        for fmt, path in report_paths.items():
            self.logger.info(f"{fmt} Report saved to: {path}")

        # 3. Generate Evaluation Charts
        EvaluationVisualizer.plot_metric_bar_chart(
            final_metrics,
            os.path.join(self.output_dir, "visuals", "quality_metrics_chart.png"),
        )

        # 4. Save Image Comparison Grids (Helper closure for the comparator)
        def forward_wrapper(b):
            ir = b["lr"].to(self.device)
            enh, rgb, _ = self.pipeline(ir)
            return enh, rgb

        self.comparator.generate_visual_samples(
            self.test_loader, forward_wrapper, num_samples=5
        )

        self.logger.info("VisionIR Benchmark Completed Successfully.")
        return final_metrics
