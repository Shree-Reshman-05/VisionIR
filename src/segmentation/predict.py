"""
CLI entry point for running segmentation inference.
"""

import argparse
from pathlib import Path
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.segmentation.inference import SegmentationInference
from src.segmentation.visualization import SegmentationVisualizer


def parse_args():
    parser = argparse.ArgumentParser(description="Run VisionIR Segmentation Inference")
    parser.add_argument("--config", type=str, required=True, help="Path to config")
    parser.add_argument(
        "--weights", type=str, required=True, help="Path to model weights"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to input GeoTIFF or directory"
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Path to output directory"
    )
    parser.add_argument(
        "--color", action="store_true", help="Output color masks instead of raw indices"
    )
    parser.add_argument(
        "--legend", action="store_true", help="Generate legend map in output dir"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = get_logger("PredictSegmentation")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    inferencer = SegmentationInference(
        config=config.get("segmentation", {}), checkpoint_path=args.weights
    )

    if args.legend:
        legend_path = out_dir / "segmentation_legend.png"
        SegmentationVisualizer.create_legend(str(legend_path))
        logger.info(f"Generated legend at {legend_path}")

    input_path = Path(args.input)
    if input_path.is_file():
        files_to_process = [input_path]
    else:
        files_to_process = list(input_path.glob("*.tif")) + list(
            input_path.glob("*.tiff")
        )

    for file_path in files_to_process:
        logger.info(f"Processing {file_path.name}...")
        out_file = out_dir / f"pred_{file_path.name}"
        inferencer.predict_geotiff(
            str(file_path), str(out_file), output_color=args.color
        )

    logger.info("Inference completed successfully.")


if __name__ == "__main__":
    main()
