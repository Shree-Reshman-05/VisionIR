"""
Pix2PixHD Generator with embedded U-Net skip structures and attention gating.
"""

import torch
import torch.nn as nn
from src.colorization.blocks import ConvInstanceNormReLU, ResidualBlock
from src.colorization.attention import SpatialChannelAttention


class Pix2PixHDGenerator(nn.Module):
    """
    Generator processing structural Enhanced IR (1 Ch) concatenated with
    a One-Hot Semantic Layout (6 Ch) to produce synthetic RGB images (3 Ch).
    """

    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 3,
        num_features: int = 64,
        num_res_blocks: int = 9,
    ) -> None:
        super().__init__()

        # Initial Front-end Conv
        self.frontend = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(
                in_channels,
                num_features,
                kernel_size=7,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.InstanceNorm2d(num_features, affine=True),
            nn.ReLU(inplace=True),
        )

        # Downsampling Encoder Layers
        self.down1 = ConvInstanceNormReLU(
            num_features, num_features * 2, kernel_size=3, stride=2, padding=1
        )
        self.down2 = ConvInstanceNormReLU(
            num_features * 2, num_features * 4, kernel_size=3, stride=2, padding=1
        )

        # Deep Bottleneck Residual Trunk with Multi-scale Attention
        res_layers = []
        for _ in range(num_res_blocks):
            res_layers.append(ResidualBlock(num_features * 4))
        self.residual_trunk = nn.Sequential(*res_layers)
        self.attention_gate = SpatialChannelAttention(num_features * 4)

        # Upsampling Decoder Layers with Skip Support
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(
                num_features * 4,
                num_features * 2,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                bias=False,
            ),
            nn.InstanceNorm2d(num_features * 2, affine=True),
            nn.ReLU(inplace=True),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(
                num_features * 2,
                num_features,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                bias=False,
            ),
            nn.InstanceNorm2d(num_features, affine=True),
            nn.ReLU(inplace=True),
        )

        # Post-processing and RGB mapping
        self.output_mapping = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(num_features, out_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh(),
        )

    def forward(
        self, enhanced_ir: torch.Tensor, semantic_mask_onehot: torch.Tensor
    ) -> torch.Tensor:
        # Fuse input tensors: Shape [B, 7, H, W]
        x = torch.cat([enhanced_ir, semantic_mask_onehot], dim=1)

        feat_initial = self.frontend(x)
        feat_down1 = self.down1(feat_initial)
        feat_down2 = self.down2(feat_down1)

        bottleneck = self.residual_trunk(feat_down2)
        bottleneck = self.attention_gate(bottleneck)

        out = self.up2(bottleneck) + feat_down1
        out = self.up1(out) + feat_initial

        rgb_out = self.output_mapping(out)
        return rgb_out
