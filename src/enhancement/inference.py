"""
Inference pipeline for the Enhancement module.
"""

import torch
from typing import Union
import numpy as np

from src.utils.logger import get_logger
from src.utils.checkpoint import load_checkpoint
from src.enhancement.generator import RRDBNet


class EnhancementInference:
    """
    Handles inference for infrared image enhancement using RRDBNet.
    """

    def __init__(
        self, model_path: str, device: Union[str, torch.device], scale: int = 4
    ) -> None:
        self.device = torch.device(device)
        self.logger = get_logger("EnhancementInference")
        self.scale = scale

        # Initialize architecture
        self.model = RRDBNet(
            num_in_ch=1, num_out_ch=1, num_feat=64, num_block=23, scale=self.scale
        )
        self.model.to(self.device)

        # Load weights
        self._load_weights(model_path)
        self.model.eval()

    def _load_weights(self, path: str) -> None:
        """Loads Generator weights from a checkpoint."""
        try:
            checkpoint = load_checkpoint(path)
            self.model.load_state_dict(checkpoint["state_dict_G"])
            self.logger.info(f"Successfully loaded enhancement model from {path}")
        except Exception as e:
            self.logger.error(f"Failed to load weights from {path}: {e}")
            raise e

    @torch.no_grad()
    def enhance_tensor(self, lr_tensor: torch.Tensor) -> torch.Tensor:
        """
        Enhance a PyTorch tensor.

        Args:
            lr_tensor (torch.Tensor): LR input [B, 1, H, W]
        Returns:
            torch.Tensor: HR output [B, 1, H*scale, W*scale]
        """
        lr_tensor = lr_tensor.to(self.device)
        sr_tensor = self.model(lr_tensor)
        sr_tensor = torch.clamp(sr_tensor, 0.0, 1.0)
        return sr_tensor

    def enhance_numpy(self, lr_img: np.ndarray) -> np.ndarray:
        """
        Enhance a Numpy array (useful for integration with GDAL/Rasterio pipeline).

        Args:
            lr_img (np.ndarray): LR input [H, W] or [H, W, 1], normalized 0-1
        Returns:
            np.ndarray: HR output [H*scale, W*scale], normalized 0-1
        """
        # Ensure dimensions [1, 1, H, W]
        if len(lr_img.shape) == 2:
            lr_img = np.expand_dims(lr_img, axis=(0, 1))
        elif len(lr_img.shape) == 3:
            lr_img = np.expand_dims(lr_img.transpose(2, 0, 1), axis=0)

        lr_tensor = torch.from_numpy(lr_img).float().to(self.device)
        sr_tensor = self.enhance_tensor(lr_tensor)

        # Convert back to numpy [H, W]
        sr_img = sr_tensor.squeeze().cpu().numpy()
        return sr_img
