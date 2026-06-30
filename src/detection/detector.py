"""
Ultralytics YOLO implementation for the VisionIR detection interface.
"""

from ultralytics import YOLO
import numpy as np
import torch
from typing import Any, Dict, List, Union

from src.utils.logger import get_logger
from src.detection.model import BaseDetector
from src.detection.utils import CLASS_NAMES


class YOLODetectorWrapper(BaseDetector):
    """
    Wrapper for Ultralytics YOLO models (YOLOv8/YOLOv11).
    """

    def __init__(self, model_version: str = "yolov8n.pt", device: str = "cuda"):
        """
        Args:
            model_version (str): Path to pretrained weights or architecture yaml.
            device (str): Compute device ('cuda' or 'cpu').
        """
        self.logger = get_logger("YOLODetector")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_version)
        self.logger.info(
            f"Initialized YOLO detector with backend: {model_version} on {self.device}"
        )

    def load_model(self, weights_path: str) -> None:
        self.model = YOLO(weights_path)
        self.logger.info(f"Loaded YOLO weights from {weights_path}")

    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        imgsz: int = 640,
        project_dir: str = "./runs/detect",
        **kwargs,
    ) -> Any:
        self.logger.info(
            f"Starting YOLO training. Epochs: {epochs}, Image Size: {imgsz}"
        )
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            device=self.device,
            project=project_dir,
            **kwargs,
        )
        return results

    def predict(
        self, image: Union[np.ndarray, str], conf: float = 0.25
    ) -> List[Dict[str, Any]]:
        """
        Inference using YOLO.
        Returns standardized dictionary format required by the BaseDetector.
        """
        # Note: ultralytics automatically handles HWC numpy arrays and file paths
        results = self.model.predict(
            source=image, conf=conf, device=self.device, verbose=False
        )

        standardized_results = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())

                # Map to our specific class names if within range, else use model defaults
                class_name = CLASS_NAMES.get(class_id, result.names[class_id])

                standardized_results.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "conf": confidence,
                        "class_id": class_id,
                        "class_name": class_name,
                    }
                )

        return standardized_results
