"""
Utility functions for evaluation tensor processing and system resource tracking.
"""

import torch
import psutil
from typing import Tuple


def denormalize_tensor(
    tensor: torch.Tensor, current_range: str = "0_1", target_range: str = "0_255"
) -> torch.Tensor:
    """
    Converts tensors between various normalization ranges required by different metrics.

    Args:
        tensor (torch.Tensor): Input tensor [B, C, H, W].
        current_range (str): "0_1", "-1_1", or "0_255".
        target_range (str): "0_1", "-1_1", or "0_255".

    Returns:
        torch.Tensor: Scaled tensor.
    """
    # First, map to [0, 1]
    if current_range == "-1_1":
        tensor = (tensor + 1.0) / 2.0
    elif current_range == "0_255":
        tensor = tensor / 255.0

    tensor = torch.clamp(tensor, 0.0, 1.0)

    # Then map to target
    if target_range == "-1_1":
        return (tensor * 2.0) - 1.0
    elif target_range == "0_255":
        return (tensor * 255.0).to(torch.uint8)

    return tensor


def get_cpu_memory_usage() -> float:
    """Returns current process CPU memory usage in MB."""
    process = psutil.Process()
    mem_info = process.memory_info()
    return mem_info.rss / (1024**2)


def get_gpu_memory_usage(device: torch.device) -> Tuple[float, float]:
    """
    Returns allocated and reserved GPU memory in MB.
    Returns (0.0, 0.0) if device is CPU.
    """
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / (1024**2)
        reserved = torch.cuda.memory_reserved(device) / (1024**2)
        return allocated, reserved
    return 0.0, 0.0
