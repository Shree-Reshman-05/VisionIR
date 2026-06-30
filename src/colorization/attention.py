"""
Attention mechanisms for spatial-semantic cross-alignment in the generator.
"""

import torch
import torch.nn as nn


class SpatialChannelAttention(nn.Module):
    """Dual-Attention block implementing complementary channel and spatial calibration."""

    def __init__(self, channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels, bias=False),
        )
        self.sigmoid_channel = nn.Sigmoid()

        # Spatial Attention
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=7, stride=1, padding=3, bias=False
        )
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel path
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        max_out = self.fc(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        channel_attn = self.sigmoid_channel(avg_out + max_out)
        x = x * channel_attn

        # Spatial path
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_cat = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_attn = self.sigmoid_spatial(self.spatial_conv(spatial_cat))

        return x * spatial_attn
