"""
CLI wrapper script to run inference using the colorization pipeline.
"""

import argparse
from src.colorization.inference import ColorizationInferencePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionIR Colorization Inference Pipeline"
    )
    parser.add_argument(
        "--weights", type=str, required=True, help="Path to checkpoint weights file"
    )
    parser.add_argument(
        "--enhanced_ir",
        type=str,
        required=True,
        help="Path to input enhanced IR GeoTIFF",
    )
    parser.add_argument(
        "--mask", type=str, required=True, help="Path to input SegFormer mask GeoTIFF"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Target location to save output RGB image",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = ColorizationInferencePipeline(checkpoint_path=args.weights)
    pipeline.process_geotiff(
        enhanced_ir_tiff=args.enhanced_ir,
        mask_tiff=args.mask,
        output_rgb_tiff=args.output,
    )


if __name__ == "__main__":
    main()
