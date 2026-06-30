"""
Standalone inference module for generating bounding boxes and JSON outputs.
"""

import os
import cv2
import json
from typing import List, Dict, Any

from src.utils.logger import get_logger
from src.detection.detector import YOLODetectorWrapper
from src.detection.visualization import DetectionVisualizer


class DetectionInference:
    """Handles runtime object detection on individual files or numpy arrays."""

    def __init__(self, weights_path: str, conf_threshold: float = 0.25):
        self.logger = get_logger("DetectionInference")
        self.detector = YOLODetectorWrapper(weights_path)
        self.conf = conf_threshold

    def process_image(
        self, image_path: str, output_dir: str, save_image: bool = True
    ) -> List[Dict[str, Any]]:
        """Reads an image, runs detection, and saves artifacts."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image {image_path} not found.")

        # OpenCV reads as BGR, convert to RGB for YOLO standard processing
        img_bgr = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        preds = self.detector.predict(img_rgb, conf=self.conf)

        file_name = os.path.basename(image_path)
        os.makedirs(output_dir, exist_ok=True)

        if save_image:
            annotated_img = DetectionVisualizer.draw_bounding_boxes(img_rgb, preds)
            out_img_path = os.path.join(output_dir, f"det_{file_name}")
            # Convert back to BGR to save using OpenCV
            cv2.imwrite(out_img_path, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
            self.logger.info(f"Saved annotated image to {out_img_path}")

        # Save JSON results
        json_path = os.path.join(output_dir, f"{os.path.splitext(file_name)[0]}.json")
        with open(json_path, "w") as f:
            json.dump(preds, f, indent=4)

        return preds
