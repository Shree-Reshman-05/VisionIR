"""
CLI entry point to launch detection model training.
"""

import argparse
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.detection.detector import YOLODetectorWrapper
from src.detection.trainer import DetectionTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train VisionIR Object Detection (YOLO)"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to main config.yaml"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    logger = get_logger("TrainDetectionMain")

    det_config = config.get("detection", {})

    logger.info("Instantiating YOLO Detector Backend...")
    # Load base architecture (e.g. yolov8n.pt or yolov11n.pt)
    detector = YOLODetectorWrapper(
        model_version=det_config.get("base_model", "yolov8n.pt"),
        device=det_config.get("device", "cuda"),
    )

    trainer = DetectionTrainer(detector=detector, config=det_config)

    try:
        trainer.train()
    except Exception as e:
        logger.error(f"Detection training failed: {str(e)}")
        raise e


if __name__ == "__main__":
    main()
