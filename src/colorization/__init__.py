"""
VisionIR Colorization Module.
Implements Pix2PixHD-based conditional GAN structures to transform enhanced
infrared images combined with semantic layouts into high-fidelity RGB imagery.
"""

from .generator import Pix2PixHDGenerator
from .discriminator import MultiScalePatchGANDiscriminator
from .model import ColorizationModelWrapper
from .losses import Pix2PixHDLossContainer
from .metrics import ColorizationMetricsTracker
from .trainer import ColorizationTrainer
from .inference import ColorizationInferencePipeline

__all__ = [
    "Pix2PixHDGenerator",
    "MultiScalePatchGANDiscriminator",
    "ColorizationModelWrapper",
    "Pix2PixHDLossContainer",
    "ColorizationMetricsTracker",
    "ColorizationTrainer",
    "ColorizationInferencePipeline",
]
