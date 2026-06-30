"""
Inference pipeline for Semantic Segmentation.
"""

import torch
import numpy as np
import rasterio
from typing import Union
from pathlib import Path

from src.utils.logger import get_logger
from src.utils.checkpoint import CheckpointManager
from src.segmentation.model import VisionIRSegFormer
from src.segmentation.utils import mask_to_rgb


class SegmentationInference:
    """Provides inference capabilities for single images and GeoTIFFs."""

    def __init__(
        self,
        config: dict,
        checkpoint_path: str,
        device: Union[str, torch.device] = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.logger = get_logger("SegInference")

        # Initialize model
        self.model = VisionIRSegFormer(
            num_classes=6,
            in_channels=config.get("in_channels", 3),
            model_size=config.get("model_size", "b0"),
            pretrained=False,
        ).to(self.device)

        # Load weights via existing checkpoint manager logic
        chkpt_mgr = CheckpointManager(config.get("checkpoint_dir", ""))
        state = chkpt_mgr.load(checkpoint_path)
        self.model.load_state_dict(state["model_state"])

        self.model.eval()
        self.logger.info("Inference model loaded successfully.")

    @torch.no_grad()
    def predict_tensor(self, img_tensor: torch.Tensor) -> np.ndarray:
        """
        Runs inference on a processed PyTorch tensor.

        Args:
            img_tensor (torch.Tensor): Tensor [1, C, H, W]

        Returns:
            np.ndarray: Predicted class mask [H, W]
        """
        img_tensor = img_tensor.to(self.device)
        outputs = self.model(img_tensor)
        logits = outputs["logits"]
        preds = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        return preds

    def predict_geotiff(
        self, input_path: str, output_path: str, output_color: bool = True
    ) -> None:
        """
        Runs inference on a GeoTIFF and saves the resulting mask,
        preserving projection and spatial coordinates.
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"GeoTIFF {input_path} not found.")

        with rasterio.open(input_path) as src:
            meta = src.meta.copy()
            img_data = src.read()  # [C, H, W]

        # Normalize/preprocess as per the existing pipeline (assuming 0-1 float)
        # Note: Heavy preprocessing should ideally leverage src.data.preprocessing
        img_tensor = torch.from_numpy(img_data).float().unsqueeze(0)

        mask = self.predict_tensor(img_tensor)

        if output_color:
            rgb_mask = mask_to_rgb(mask)
            meta.update(count=3, dtype="uint8")
            with rasterio.open(output_path, "w", **meta) as dst:
                for i in range(3):
                    dst.write(rgb_mask[:, :, i], i + 1)
        else:
            meta.update(count=1, dtype="uint8")
            with rasterio.open(output_path, "w", **meta) as dst:
                dst.write(mask.astype(np.uint8), 1)

        self.logger.info(f"Saved prediction to {output_path}")
