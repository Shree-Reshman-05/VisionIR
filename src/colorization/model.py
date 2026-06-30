"""
High-level encapsulation wrapper for standard colorization runtime orchestration.
"""

import torch
from src.colorization.generator import Pix2PixHDGenerator
from src.colorization.discriminator import MultiScalePatchGANDiscriminator


class ColorizationModelWrapper:
    """Consolidates spatial networks for single-point pipeline allocation."""

    def __init__(
        self, num_classes: int = 6, num_scales: int = 3, device: str = "cuda"
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 1 Ch Enhanced IR + 6 Ch Mask One-hot = 7 Ch Input
        self.gen = Pix2PixHDGenerator(in_channels=1 + num_classes, out_channels=3).to(
            self.device
        )
        # 7 Ch Condition + 3 Ch RGB Target = 10 Ch Input
        self.disc = MultiScalePatchGANDiscriminator(
            in_channels=1 + num_classes + 3, num_scales=num_scales
        ).to(self.device)

    def train_mode(self) -> None:
        self.gen.train()
        self.disc.train()

    def eval_mode(self) -> None:
        self.gen.eval()
        self.disc.eval()
