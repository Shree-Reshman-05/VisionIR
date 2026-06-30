"""
Generator architecture (RRDBNet) for Real-ESRGAN.
"""

import math
import torch
from torch import nn
from src.enhancement.rrdb import RRDB
from src.enhancement.utils import make_layer


class RRDBNet(nn.Module):
    """
    Real-ESRGAN Generator Network.
    """

    def __init__(
        self,
        num_in_ch: int = 1,  # 1 for standard Infrared
        num_out_ch: int = 1,  # 1 for enhanced Infrared
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
        scale: int = 4,
    ) -> None:
        """
        Args:
            num_in_ch (int): Number of input channels.
            num_out_ch (int): Number of output channels.
            num_feat (int): Number of features in RRDB.
            num_block (int): Number of RRDB blocks.
            num_grow_ch (int): Growth channel number in RDB.
            scale (int): Upsampling scale factor (e.g., 2, 4).
        """
        super().__init__()
        self.scale = scale

        # Initial Convolution
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)

        # RRDB Trunk
        self.body = make_layer(
            lambda: RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch), num_block
        )

        # Trunk Convolution
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsampling
        self.upsampler = self._make_upsampler(num_feat, scale)

        # Output Convolutions
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def _make_upsampler(self, num_feat: int, scale: int) -> nn.Sequential:
        """Constructs the PixelShuffle upsampling pipeline."""
        layers = []
        if scale == 2 or scale == 4 or scale == 8:
            for _ in range(int(math.log2(scale))):
                layers.append(nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1))
                layers.append(nn.PixelShuffle(2))
        elif scale == 3:
            layers.append(nn.Conv2d(num_feat, num_feat * 9, 3, 1, 1))
            layers.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f"Scale {scale} is not supported.")
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input LR tensor [B, C, H, W]

        Returns:
            torch.Tensor: Output HR tensor [B, C, H*scale, W*scale]
        """
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        feat = self.upsampler(feat)
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out
