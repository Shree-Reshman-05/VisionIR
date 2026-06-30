"""
VisionIR Segmentation Module.
Provides SegFormer-based semantic segmentation, specialized losses, metrics,
training loops, and visualization tools for multi-spectral satellite imagery.
"""

from .model import VisionIRSegFormer
from .losses import CombinedSegmentationLoss, FocalLoss, DiceLoss
from .metrics import SegmentationMetrics
from .trainer import SegmentationTrainer
from .inference import SegmentationInference
from .visualization import SegmentationVisualizer
from .utils import CLASS_NAMES, CLASS_COLORS

__all__ = [
    "VisionIRSegFormer",
    "CombinedSegmentationLoss",
    "FocalLoss",
    "DiceLoss",
    "SegmentationMetrics",
    "SegmentationTrainer",
    "SegmentationInference",
    "SegmentationVisualizer",
    "CLASS_NAMES",
    "CLASS_COLORS",
]
