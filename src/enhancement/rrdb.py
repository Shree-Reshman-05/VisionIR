"""
Residual-in-Residual Dense Block (RRDB) implementation.
"""

import torch
from torch import nn
from src.enhancement.utils import default_init_weights


class ResidualDenseBlock(nn.Module):
    """
    Residual Dense Block.
    Contains 5 convolutional layers with dense connections.
    """

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        """
        Args:
            num_feat (int): Channel number of intermediate features.
            num_grow_ch (int): Channels for each growth layer.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # Initialization
        default_init_weights(
            [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5], 0.1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dense connections."""
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        # Empirically, scaling residual by 0.2 helps stabilize training
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """
    Residual in Residual Dense Block.
    Contains 3 Residual Dense Blocks.
    """

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        """
        Args:
            num_feat (int): Channel number of intermediate features.
            num_grow_ch (int): Channels for each growth layer.
        """
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual in residual connections."""
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x
