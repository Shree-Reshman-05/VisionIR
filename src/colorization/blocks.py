"""
Structural building blocks for the Pix2PixHD Generator and Discriminator paths.
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from typing import Type


class ConvInstanceNormReLU(nn.Module):
    """Standard Convolution -> InstanceNorm -> Activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        activation: Type[nn.Module] = nn.ReLU,
        use_spectral_norm: bool = False,
    ) -> None:
        super().__init__()
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, bias=False
        )
        self.conv = spectral_norm(conv) if use_spectral_norm else conv
        self.norm = nn.InstanceNorm2d(out_channels, affine=True)
        self.act = activation(inplace=True) if activation == nn.ReLU else activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualBlock(nn.Module):
    """Classic Residual Block with Instance Normalization."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.norm1 = nn.InstanceNorm2d(channels, affine=True)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.norm2 = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return out + residual
