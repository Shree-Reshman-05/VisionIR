"""
Helper functions for color transformations and tensor formatting.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple

# Class color targets matching project specification
SEMANTIC_COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 255),  # Water -> Blue
    1: (0, 128, 0),  # Forest -> Green
    2: (128, 128, 128),  # Urban -> Gray
    3: (0, 255, 0),  # Agriculture -> Light Green
    4: (50, 50, 50),  # Road -> Dark Gray
    5: (165, 42, 42),  # Bare Land -> Brown
}


def convert_mask_to_onehot(mask: torch.Tensor, num_classes: int = 6) -> torch.Tensor:
    """
    Transforms single-channel class indices [B, 1, H, W] or [B, H, W]
    into a multi-channel one-hot tensor [B, num_classes, H, W].
    """
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    b, _, h, w = mask.size()
    one_hot = torch.zeros(b, num_classes, h, w, device=mask.device)
    one_hot.scatter_(1, mask.long(), 1.0)
    return one_hot


def weights_init(m: nn.Module) -> None:
    """Standard initial layer initialization for stable GAN dynamics."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1 or classname.find("InstanceNorm") != -1:
        if m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
