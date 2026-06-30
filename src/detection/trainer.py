"""
Training orchestrator for object detection.
"""

from typing import Dict, Any
from src.utils.logger import get_logger
from src.detection.detector import YOLODetectorWrapper


class DetectionTrainer:
    """Manages YOLO model training and configuration."""

    def __init__(self, detector: YOLODetectorWrapper, config: Dict[str, Any]):
        self.logger = get_logger("DetectionTrainer")
        self.detector = detector
        self.config = config

    def train(self) -> None:
        """Executes YOLOv11/v8 training loop based on config parameters."""

        data_yaml = self.config.get("data_yaml_path", "./dataset.yaml")
        epochs = self.config.get("epochs", 100)
        imgsz = self.config.get("img_size", 640)
        batch = self.config.get("batch_size", 16)
        project = self.config.get("project_dir", "./runs/detect")
        name = self.config.get("experiment_name", "visionir_yolo")

        self.logger.info("Initializing Object Detection Training...")
        self.logger.info(f"Data: {data_yaml}, Epochs: {epochs}, Batch: {batch}")

        # Ultralytics handles its own checkpointing natively, but we trigger the train command here
        results = self.detector.train(
            data_yaml=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=project,
            name=name,
            exist_ok=True,
            amp=self.config.get("use_amp", True),
        )

        self.logger.info("Detection Training Completed.")
