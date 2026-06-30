"""
Discriminator and High-Level Model Wrapper for Enhancement.
"""

import torch
from torch import nn
from torch.nn.utils import spectral_norm


class UNetDiscriminatorSN(nn.Module):
    """
    U-Net style Discriminator with Spectral Normalization,
    used in Real-ESRGAN to handle complex artifacts.
    """

    def __init__(self, num_in_ch: int = 1, num_feat: int = 64) -> None:
        """
        Args:
            num_in_ch (int): Number of input channels.
            num_feat (int): Base number of feature channels.
        """
        super().__init__()

        # Downsample
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.conv1 = spectral_norm(
            nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False)
        )
        self.conv2 = spectral_norm(
            nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False)
        )
        self.conv3 = spectral_norm(
            nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False)
        )
        self.conv4 = spectral_norm(
            nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        )

        # Upsample
        self.conv5 = spectral_norm(
            nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False)
        )
        self.conv6 = spectral_norm(
            nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False)
        )
        self.conv7 = spectral_norm(
            nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False)
        )

        self.conv8 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(0.2, True)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of Discriminator."""
        x0 = self.lrelu(self.conv0(x))
        x1 = self.lrelu(self.conv1(x0))
        x2 = self.lrelu(self.conv2(x1))
        x3 = self.lrelu(self.conv3(x2))
        x4 = self.lrelu(self.conv4(x3))

        x4 = self.lrelu(self.conv5(self.up(x4)))
        x4 = x4 + x3
        x4 = self.lrelu(self.conv6(self.up(x4)))
        x4 = x4 + x2
        x4 = self.lrelu(self.conv7(self.up(x4)))
        x4 = x4 + x1
        x4 = self.lrelu(self.conv8(self.up(x4)))
        x4 = x4 + x0

        out = self.conv9(x4)
        return out


class EnhancementModel:
    """
    Wrapper for Generator and Discriminator logic.
    """

    def __init__(self, generator: nn.Module, discriminator: nn.Module = None):
        self.generator = generator
        self.discriminator = discriminator

    def to(self, device: torch.device):
        self.generator.to(device)
        if self.discriminator:
            self.discriminator.to(device)
        return self
