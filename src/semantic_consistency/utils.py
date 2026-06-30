"""
Utility functions for semantic consistency checking and boundary extraction.
"""

import torch
import torch.nn.functional as F


def create_one_hot(targets: torch.Tensor, num_classes: int = 6) -> torch.Tensor:
    """
    Converts a class index mask to a one-hot tensor format.

    Args:
        targets (torch.Tensor): Tensor of shape [B, H, W] containing class indices.
        num_classes (int): Total number of semantic classes.

    Returns:
        torch.Tensor: One-hot encoded tensor of shape [B, num_classes, H, W].
    """
    if targets.dim() == 4 and targets.size(1) == 1:
        targets = targets.squeeze(1)

    # Shape: [B, H, W, C] -> [B, C, H, W]
    one_hot = (
        F.one_hot(targets.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    )
    return one_hot


def extract_differentiable_boundaries(soft_probs: torch.Tensor) -> torch.Tensor:
    """
    Extracts spatial boundaries/edges from semantic probability maps or one-hot masks
    using a fixed Laplacian filter. This operation is fully differentiable.

    Args:
        soft_probs (torch.Tensor): Probabilities or one-hot masks [B, C, H, W].

    Returns:
        torch.Tensor: Boundary magnitude map [B, C, H, W].
    """
    device = soft_probs.device
    channels = soft_probs.size(1)

    # Define 3x3 Laplacian kernel for edge detection
    laplacian_kernel = (
        torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], device=device
        )
        .unsqueeze(0)
        .unsqueeze(0)
    )

    # Expand kernel for depthwise convolution
    laplacian_kernel = laplacian_kernel.expand(channels, 1, 3, 3)

    # Apply depthwise convolution
    edges = F.conv2d(soft_probs, weight=laplacian_kernel, padding=1, groups=channels)

    # Absolute magnitude of edges
    edge_magnitude = torch.abs(edges)

    # Clamp to ensure stability (0 to 1)
    return torch.clamp(edge_magnitude, 0.0, 1.0)
