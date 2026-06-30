"""
Multi-Scale PatchGAN Discriminator utilizing Spectral Normalization.
"""

import torch
import torch.nn as nn
from typing import List, Tuple
from torch.nn.utils import spectral_norm


class SinglePatchGANDiscriminator(nn.Module):
    """Individual PatchGAN classifier mapping architectural features to reality indicators."""

    def __init__(
        self, in_channels: int, num_filters: int = 64, num_layers: int = 3
    ) -> None:
        super().__init__()
        layers = []

        # Initial Layer without Spectral Normalization or explicit matching dependency
        layers.append(
            nn.Sequential(
                nn.Conv2d(in_channels, num_filters, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )
        )

        curr_filters = num_filters
        for i in range(1, num_layers):
            next_filters = min(curr_filters * 2, 512)
            layers.append(
                nn.Sequential(
                    spectral_norm(
                        nn.Conv2d(
                            curr_filters,
                            next_filters,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                            bias=False,
                        )
                    ),
                    nn.InstanceNorm2d(next_filters, affine=True),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            curr_filters = next_filters

        # Final Class Mapping Layer
        final_filters = min(curr_filters * 2, 512)
        layers.append(
            nn.Sequential(
                spectral_norm(
                    nn.Conv2d(
                        curr_filters,
                        final_filters,
                        kernel_size=4,
                        stride=1,
                        padding=1,
                        bias=False,
                    )
                ),
                nn.InstanceNorm2d(final_filters, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            )
        )

        layers.append(nn.Conv2d(final_filters, 1, kernel_size=4, stride=1, padding=1))
        self.model_steps = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        features = []
        out = x
        for step in self.model_steps:
            out = step(out)
            features.append(out)
        return out, features[:-1]


class MultiScalePatchGANDiscriminator(nn.Module):
    """Composite Multi-scale PatchGAN containing multiple resolution sub-discriminators."""

    def __init__(self, in_channels: int = 10, num_scales: int = 3) -> None:
        super().__init__()
        self.num_scales = num_scales
        self.discriminators = nn.ModuleList(
            [
                SinglePatchGANDiscriminator(in_channels=in_channels)
                for _ in range(num_scales)
            ]
        )
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(
        self, condition: torch.Tensor, target: torch.Tensor
    ) -> List[Tuple[torch.Tensor, List[torch.Tensor]]]:
        # Concatenate condition [B, 7, H, W] and target/prediction [B, 3, H, W] -> [B, 10, H, W]
        x = torch.cat([condition, target], dim=1)
        outputs = []

        for i, disc in enumerate(self.discriminators):
            out, feats = disc(x)
            outputs.append((out, feats))
            if i < self.num_scales - 1:
                x = self.downsample(x)

        return outputs
