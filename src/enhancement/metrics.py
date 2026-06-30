"""
Evaluation metrics: PSNR and SSIM.
"""

import math
import torch
import torch.nn.functional as F


def calculate_psnr(
    img1: torch.Tensor, img2: torch.Tensor, max_val: float = 1.0
) -> float:
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio) between two tensors.

    Args:
        img1, img2 (torch.Tensor): Tensors of shape [B, C, H, W]
        max_val (float): Maximum value of the image (1.0 or 255.0)

    Returns:
        float: PSNR value
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(max_val / math.sqrt(mse))


def create_window(window_size: int, channel: int) -> torch.Tensor:
    """Create 1D Gaussian window."""

    def gaussian(window_size: int, sigma: float):
        gauss = torch.tensor(
            [
                math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
                for x in range(window_size)
            ]
        )
        return gauss / gauss.sum()

    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def calculate_ssim(
    img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, max_val: float = 1.0
) -> float:
    """
    Calculate SSIM (Structural Similarity Index) between two tensors.

    Args:
        img1, img2 (torch.Tensor): Tensors of shape [B, C, H, W]
        window_size (int): Size of gaussian window
        max_val (float): Max value of images

    Returns:
        float: SSIM value
    """
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean().item()
