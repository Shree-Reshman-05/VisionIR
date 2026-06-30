"""
VisionIR Enhancement Module.
Provides Real-ESRGAN based models, training pipelines, and inference scripts 
for infrared satellite image enhancement.
"""

from .rrdb import ResidualDenseBlock, RRDB
from .generator import RRDBNet
from .model import UNetDiscriminatorSN, EnhancementModel
from .losses import PerceptualLoss, GANLoss
from .metrics import calculate_psnr, calculate_ssim
from .trainer import EnhancementTrainer
from .inference import EnhancementInference

__all__ = [
    "ResidualDenseBlock",
    "RRDB",
    "RRDBNet",
    "UNetDiscriminatorSN",
    "EnhancementModel",
    "PerceptualLoss",
    "GANLoss",
    "calculate_psnr",
    "calculate_ssim",
    "EnhancementTrainer",
    "EnhancementInference",
]
