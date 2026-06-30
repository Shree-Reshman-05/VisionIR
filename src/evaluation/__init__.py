"""
VisionIR Evaluation Module.
Provides comprehensive benchmarking, metric computation (PSNR, SSIM, FID, LPIPS), 
hardware performance tracking, and automated report generation.
"""

from .utils import denormalize_tensor
from .psnr import PSNREvaluator
from .ssim import SSIMEvaluator
from .lpips import LPIPSEvaluator
from .fid import FIDEvaluator
from .metrics import QualityMetricsAggregator
from .inference_time import PerformanceTracker
from .comparison import PipelineComparator
from .visualization import EvaluationVisualizer
from .report_generator import ReportGenerator
from .benchmark import VisionIRBenchmark

__all__ = [
    "denormalize_tensor",
    "PSNREvaluator",
    "SSIMEvaluator",
    "LPIPSEvaluator",
    "FIDEvaluator",
    "QualityMetricsAggregator",
    "PerformanceTracker",
    "PipelineComparator",
    "EvaluationVisualizer",
    "ReportGenerator",
    "VisionIRBenchmark",
]
