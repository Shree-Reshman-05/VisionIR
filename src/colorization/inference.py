"""
Inference production logic for high-fidelity RGB generation.
"""

import torch
import numpy as np
import rasterio
from src.colorization.generator import Pix2PixHDGenerator
from src.colorization.utils import convert_mask_to_onehot


class ColorizationInferencePipeline:
    """Handles runtime inference execution across raw tensors and GeoTIFF inputs."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Instantiate and load trained generator weights
        self.gen = Pix2PixHDGenerator(in_channels=7, out_channels=3)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.gen.load_state_dict(checkpoint["gen_state"])
        self.gen.to(self.device)
        self.gen.eval()

    @torch.no_grad()
    def process_tensors(
        self, enhanced_ir: torch.Tensor, semantic_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Runs inference on processed PyTorch input tensors.
        Inputs: enhanced_ir [B, 1, H, W], semantic_mask [B, H, W]
        Returns: synthetic RGB tensor [B, 3, H, W] scaled between [0, 1].
        """
        enhanced_ir = enhanced_ir.to(self.device)
        semantic_mask = semantic_mask.to(self.device)

        one_hot_mask = convert_mask_to_onehot(semantic_mask, num_classes=6)
        prediction = self.gen(enhanced_ir, one_hot_mask)

        # Rescale domain values from [-1, 1] to standard [0, 1] display scale
        normalized_rgb = torch.clamp((prediction + 1.0) * 0.5, 0.0, 1.0)
        return normalized_rgb

    def process_geotiff(
        self, enhanced_ir_tiff: str, mask_tiff: str, output_rgb_tiff: str
    ) -> None:
        """Runs image conversion on input GeoTIFF paths, maintaining spatial projection properties."""
        with rasterio.open(enhanced_ir_tiff) as src_ir, rasterio.open(
            mask_tiff
        ) as src_mask:
            ir_arr = src_ir.read(1)
            mask_arr = src_mask.read(1)
            meta = src_ir.meta.copy()

        # Rescale arrays to match structural runtime shapes
        ir_tensor = torch.from_numpy(ir_arr).float().unsqueeze(0).unsqueeze(0)
        # Normalize input to domain values of [0, 1]
        ir_tensor = (ir_tensor - ir_tensor.min()) / (
            ir_tensor.max() - ir_tensor.min() + 1e-8
        )
        mask_tensor = torch.from_numpy(mask_arr).long().unsqueeze(0)

        pred_rgb_tensor = self.process_tensors(ir_tensor, mask_tensor)
        pred_rgb_np = (pred_rgb_tensor.squeeze(0).cpu().numpy() * 255.0).astype(
            np.uint8
        )

        # Update metadata to output as a 3-channel RGB image
        meta.update(count=3, dtype="uint8")
        with rasterio.open(output_rgb_tiff, "w", **meta) as dst:
            for i in range(3):
                dst.write(pred_rgb_np[i], i + 1)
