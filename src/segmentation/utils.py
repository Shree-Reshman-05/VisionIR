"""
Segmentation-specific utilities, class definitions, and color mappings.
"""

import torch
import numpy as np
from typing import Dict, Tuple

# Class definitions based on project requirements
CLASS_NAMES: Dict[int, str] = {
    0: "Water",
    1: "Forest",
    2: "Urban",
    3: "Agriculture",
    4: "Road",
    5: "Bare Land",
}

# RGB Color mappings for visualization
CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 119, 190),  # Water: Blue
    1: (34, 139, 34),  # Forest: Forest Green
    2: (128, 128, 128),  # Urban: Gray
    3: (218, 165, 32),  # Agriculture: Goldenrod
    4: (0, 0, 0),  # Road: Black
    5: (139, 69, 19),  # Bare Land: Saddle Brown
}


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """
    Converts a single-channel discrete class mask into an RGB image.

    Args:
        mask (np.ndarray): 2D array of class indices (H, W).

    Returns:
        np.ndarray: 3D RGB array (H, W, 3) of type uint8.
    """
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_idx, color in CLASS_COLORS.items():
        rgb[mask == class_idx] = color

    return rgb


def get_class_weights(frequencies: torch.Tensor, epsilon: float = 1e-5) -> torch.Tensor:
    """
    Calculates inverse frequency weights for class imbalance handling.

    Args:
        frequencies (torch.Tensor): Tensor containing pixel counts per class.
        epsilon (float): Small value to prevent division by zero.

    Returns:
        torch.Tensor: Normalized weights per class.
    """
    weights = 1.0 / (frequencies + epsilon)
    return weights / weights.sum()
