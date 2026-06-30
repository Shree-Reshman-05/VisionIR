"""
Visualization utilities for drawing bounding boxes and detection analysis charts.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any

from src.detection.utils import CLASS_COLORS


class DetectionVisualizer:
    """Handles rendering of bounding boxes and statistical charts."""

    @staticmethod
    def draw_bounding_boxes(
        image: np.ndarray, predictions: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        Draws bounding boxes and confidence labels on an image.
        Assumes image is RGB HWC numpy array.
        """
        # Convert to BGR for OpenCV drawing, then back to RGB
        img_bgr = cv2.cvtColor(
            (image * 255).astype(np.uint8) if image.dtype != np.uint8 else image.copy(),
            cv2.COLOR_RGB2BGR,
        )

        for pred in predictions:
            x1, y1, x2, y2 = map(int, pred["bbox"])
            conf = pred["conf"]
            cls_id = pred["class_id"]
            cls_name = pred["class_name"]

            color = CLASS_COLORS.get(cls_id, (0, 255, 0))
            # OpenCV uses BGR
            color_bgr = (color[2], color[1], color[0])

            # Draw Box
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color_bgr, 2)

            # Draw Label
            label = f"{cls_name} {conf:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(img_bgr, (x1, y1 - 20), (x1 + text_w, y1), color_bgr, -1)
            cv2.putText(
                img_bgr,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def plot_count_comparison(
        counts_ir: Dict[str, int],
        counts_enh: Dict[str, int],
        counts_rgb: Dict[str, int],
        save_path: str,
    ) -> None:
        """Plots a grouped bar chart comparing object counts across modalities."""
        all_classes = sorted(
            list(
                set(counts_ir.keys()) | set(counts_enh.keys()) | set(counts_rgb.keys())
            )
        )

        vals_ir = [counts_ir.get(c, 0) for c in all_classes]
        vals_enh = [counts_enh.get(c, 0) for c in all_classes]
        vals_rgb = [counts_rgb.get(c, 0) for c in all_classes]

        x = np.arange(len(all_classes))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, vals_ir, width, label="Raw IR", color="gray")
        ax.bar(x, vals_enh, width, label="Enhanced IR", color="blue")
        ax.bar(x + width, vals_rgb, width, label="Generated RGB", color="green")

        ax.set_ylabel("Object Count")
        ax.set_title("Detection Object Counts Across Modalities")
        ax.set_xticks(x)
        ax.set_xticklabels(all_classes, rotation=45, ha="right")
        ax.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_side_by_side(
        img_ir: np.ndarray, img_enh: np.ndarray, img_rgb: np.ndarray, save_path: str
    ) -> None:
        """Plots three annotated images side-by-side."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(img_ir)
        axes[0].set_title("1. Detection on Raw IR")
        axes[0].axis("off")

        axes[1].imshow(img_enh)
        axes[1].set_title("2. Detection on Enhanced IR")
        axes[1].axis("off")

        axes[2].imshow(img_rgb)
        axes[2].set_title("3. Detection on Generated RGB")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
