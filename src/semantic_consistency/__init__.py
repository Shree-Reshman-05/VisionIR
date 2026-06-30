"""
VisionIR Semantic Consistency Module.
Enforces object preservation, boundary alignment, and prevents hallucinations 
by routing generated RGB outputs back through the SegFormer semantic engine.
"""

from .utils import extract_differentiable_boundaries, create_one_hot
from .consistency_checker import SemanticConsistencyChecker
from .semantic_loss import CompositeSemanticLoss
from .metrics import SemanticConsistencyMetrics
from .semantic_engine import SemanticConsistencyEngine
from .visualization import SemanticVisualizer
from .trainer import SemanticConsistencyTrainer

__all__ = [
    "extract_differentiable_boundaries",
    "create_one_hot",
    "SemanticConsistencyChecker",
    "CompositeSemanticLoss",
    "SemanticConsistencyMetrics",
    "SemanticConsistencyEngine",
    "SemanticVisualizer",
    "SemanticConsistencyTrainer",
]
