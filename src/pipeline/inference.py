"""
Unified Inference Interfaces for standard images and geospatial data.
"""

import os
import glob
import cv2
import rasterio
import torch
import numpy as np
from typing import List

from src.utils.logger import get_logger
from src.pipeline.pipeline_manager import PipelineManager
from src.pipeline.workflow import VisionIRWorkflow
from src.pipeline.utils import PipelineResult


class PipelineInference:
    """Handles parsing inputs, routing to workflow, and saving formatted outputs."""

    def __init__(
        self, manager: PipelineManager, output_dir: str = "./pipeline_outputs"
    ):
        self.logger = get_logger("PipelineInference")
        self.manager = manager
        self.workflow = VisionIRWorkflow(manager)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _prepare_tensor(self, img_np: np.ndarray) -> torch.Tensor:
        """Normalizes and prepares HWC numpy array to BCHW tensor."""
        if len(img_np.shape) == 2:
            img_np = np.expand_dims(img_np, axis=-1)
        # Assuming model expects 1 channel IR
        if img_np.shape[2] > 1:
            img_np = img_np[:, :, 0:1]  # Extract first band

        tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float().unsqueeze(0)
        # Normalize to [0, 1]
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor

    def process_single_image(self, image_path: str) -> PipelineResult:
        """Runs the pipeline on a standard image file (PNG/JPG)."""
        self.logger.info(f"Processing image: {image_path}")
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")

        tensor = self._prepare_tensor(img)
        result = self.workflow.execute(tensor)
        self._save_artifacts(result, os.path.basename(image_path).split(".")[0])
        return result

    def process_geotiff(self, tiff_path: str) -> PipelineResult:
        """Runs the pipeline on a GeoTIFF, saving geospatial artifacts."""
        self.logger.info(f"Processing GeoTIFF: {tiff_path}")
        with rasterio.open(tiff_path) as src:
            meta = src.meta.copy()
            img = src.read(1)  # Read Band 1

        tensor = self._prepare_tensor(img)
        result = self.workflow.execute(tensor)

        # Save GeoTIFF Colorized RGB Output
        if result.colorized_rgb is not None:
            out_tiff = os.path.join(
                self.output_dir, f"colorized_{os.path.basename(tiff_path)}"
            )
            rgb_img = (result.colorized_rgb[0] * 255).astype(np.uint8)
            meta.update(count=3, dtype="uint8")
            with rasterio.open(out_tiff, "w", **meta) as dst:
                for i in range(3):
                    dst.write(rgb_img[i], i + 1)
            result.output_paths["geotiff_rgb"] = out_tiff

        self._save_artifacts(result, os.path.basename(tiff_path).split(".")[0])
        return result

    def process_folder(self, folder_path: str) -> List[PipelineResult]:
        """Iterates over a directory containing TIF or PNG images."""
        files = glob.glob(
            os.path.join(folder_path, "*.[tp][in][fg]*")
        )  # Matches tif, tiff, png, jpg
        self.logger.info(f"Found {len(files)} files in {folder_path}")

        results = []
        for file in files:
            if file.lower().endswith((".tif", ".tiff")):
                res = self.process_geotiff(file)
            else:
                res = self.process_single_image(file)
            results.append(res)
        return results

    def _save_artifacts(self, result: PipelineResult, base_name: str) -> None:
        """Saves internal numpy arrays to disk for review."""
        if result.colorized_rgb is not None:
            rgb_path = os.path.join(self.output_dir, f"{base_name}_rgb.png")
            # Convert RGB [0,1] BCHW back to BGR HWC for cv2
            rgb_hwc = (result.colorized_rgb[0].transpose(1, 2, 0) * 255).astype(
                np.uint8
            )
            cv2.imwrite(rgb_path, cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR))
            result.output_paths["rgb_png"] = rgb_path
