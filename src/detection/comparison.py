"""
Cross-modality detection comparison engine.
Calculates the 'Detection Gain' provided by the Enhancement and Colorization modules.
"""

import os
import time
import numpy as np
from typing import Dict, Any

from src.utils.logger import get_logger
from src.detection.detector import YOLODetectorWrapper
from src.detection.metrics import DetectionMetricsCalculator
from src.detection.visualization import DetectionVisualizer


class DetectionModalityComparator:
    """Evaluates how enhancement and colorization improve object detection."""

    def __init__(self, detector: YOLODetectorWrapper, output_dir: str):
        self.detector = detector
        self.output_dir = output_dir
        self.logger = get_logger("DetectionComparator")
        os.makedirs(self.output_dir, exist_ok=True)

    def evaluate_triplet(
        self,
        raw_ir: np.ndarray,
        enh_ir: np.ndarray,
        gen_rgb: np.ndarray,
        sample_id: str = "0",
    ) -> Dict[str, Any]:
        """
        Runs detection on all three modalities and generates a comparison report and visuals.
        Assumes inputs are HWC numpy arrays.
        """
        self.logger.info(f"Running comparative detection on sample {sample_id}...")

        # Inference Modality 1: Raw IR
        # If raw_ir is single channel, duplicate to 3 for YOLO
        if len(raw_ir.shape) == 2 or raw_ir.shape[-1] == 1:
            raw_ir_3c = np.stack((raw_ir.squeeze(),) * 3, axis=-1)
        else:
            raw_ir_3c = raw_ir

        t0 = time.time()
        preds_ir = self.detector.predict(raw_ir_3c)
        fps_ir = DetectionMetricsCalculator.calculate_fps(t0, time.time())

        # Inference Modality 2: Enhanced IR
        if len(enh_ir.shape) == 2 or enh_ir.shape[-1] == 1:
            enh_ir_3c = np.stack((enh_ir.squeeze(),) * 3, axis=-1)
        else:
            enh_ir_3c = enh_ir

        preds_enh = self.detector.predict(enh_ir_3c)

        # Inference Modality 3: Generated RGB
        preds_rgb = self.detector.predict(gen_rgb)

        # Calculate Object Counts
        counts_ir = DetectionMetricsCalculator.get_object_counts(preds_ir)
        counts_enh = DetectionMetricsCalculator.get_object_counts(preds_enh)
        counts_rgb = DetectionMetricsCalculator.get_object_counts(preds_rgb)

        # Calculate Gain (RGB count vs Raw IR count)
        total_ir = sum(counts_ir.values())
        total_rgb = sum(counts_rgb.values())
        detection_gain = ((total_rgb - total_ir) / max(1, total_ir)) * 100

        self.logger.info(
            f"Total Objects -> IR: {total_ir}, Enh: {sum(counts_enh.values())}, RGB: {total_rgb}. Gain: {detection_gain:.2f}%"
        )

        # Visualization: Annotated Images
        vis_ir = DetectionVisualizer.draw_bounding_boxes(raw_ir_3c, preds_ir)
        vis_enh = DetectionVisualizer.draw_bounding_boxes(enh_ir_3c, preds_enh)
        vis_rgb = DetectionVisualizer.draw_bounding_boxes(gen_rgb, preds_rgb)

        grid_path = os.path.join(self.output_dir, f"detection_grid_{sample_id}.png")
        DetectionVisualizer.plot_side_by_side(vis_ir, vis_enh, vis_rgb, grid_path)

        chart_path = os.path.join(self.output_dir, f"count_chart_{sample_id}.png")
        DetectionVisualizer.plot_count_comparison(
            counts_ir, counts_enh, counts_rgb, chart_path
        )

        return {
            "FPS": fps_ir,
            "Counts_IR": counts_ir,
            "Counts_Enh": counts_enh,
            "Counts_RGB": counts_rgb,
            "Detection_Gain_%": detection_gain,
        }
