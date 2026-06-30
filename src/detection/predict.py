"""
CLI tool for running object detection inference on images.
"""

import argparse
import glob
import os
from src.utils.logger import get_logger
from src.detection.inference import DetectionInference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VisionIR Detection Inference")
    parser.add_argument(
        "--weights", type=str, required=True, help="Path to trained YOLO .pt weights"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to input image or directory"
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Output directory for predictions"
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("PredictDetection")

    logger.info(f"Loading detector weights from {args.weights}")
    inferencer = DetectionInference(weights_path=args.weights, conf_threshold=args.conf)

    input_path = args.input
    if os.path.isfile(input_path):
        files = [input_path]
    else:
        files = glob.glob(os.path.join(input_path, "*.*"))
        # Filter for basic image types
        files = [
            f
            for f in files
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        ]

    logger.info(f"Found {len(files)} files to process.")

    for file in files:
        inferencer.process_image(file, args.output)

    logger.info("Detection predictions complete.")


if __name__ == "__main__":
    main()
