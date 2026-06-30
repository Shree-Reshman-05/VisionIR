"""
VisionIR Pipeline Orchestration Module.
Provides unified interfaces for end-to-end inference, coordinated training, 
and full-system benchmarking.
"""

from .utils import PipelineResult
from .pipeline_manager import PipelineManager
from .workflow import VisionIRWorkflow
from .inference import PipelineInference
from .trainer import PipelineTrainer
from .pipeline import VisionIR

__all__ = [
    "PipelineResult",
    "PipelineManager",
    "VisionIRWorkflow",
    "PipelineInference",
    "PipelineTrainer",
    "VisionIR",
]
