"""
VisionIR Object Detection Module.
Provides object detection (YOLO-based), evaluation, and cross-modality comparison 
(Raw IR vs Enhanced IR vs Generated RGB).
"""

from .detector import YOLODetectorWrapper
from .trainer import DetectionTrainer
from .inference import DetectionInference
from .metrics import DetectionMetricsCalculator
from .visualization import DetectionVisualizer
from .comparison import DetectionModalityComparator
from .utils import CLASS_NAMES, CLASS_COLORS

__all__ = [
    "YOLODetectorWrapper",
    "DetectionTrainer",
    "DetectionInference",
    "DetectionMetricsCalculator",
    "DetectionVisualizer",
    "DetectionModalityComparator",
    "CLASS_NAMES",
    "CLASS_COLORS",
]
