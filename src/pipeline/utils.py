"""
Data structures and utilities for the unified VisionIR pipeline.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np


@dataclass
class PipelineResult:
    """
    Standardized structured output for end-to-end VisionIR inference.
    Allows graceful degradation (Optional fields) if a specific stage fails.
    """

    raw_ir: Optional[np.ndarray] = None
    enhanced_ir: Optional[np.ndarray] = None
    semantic_mask: Optional[np.ndarray] = None
    colorized_rgb: Optional[np.ndarray] = None

    # Semantic consistency between required layout and generated layout
    consistency_metrics: Dict[str, float] = field(default_factory=dict)

    # Detection comparison across modalities
    detection_results: Dict[str, Any] = field(default_factory=dict)

    # Image Quality metrics (if ground truth was provided)
    evaluation_metrics: Dict[str, float] = field(default_factory=dict)

    # Saved file paths for artifacts
    output_paths: Dict[str, str] = field(default_factory=dict)

    # Track any failures in the pipeline
    errors: Dict[str, str] = field(default_factory=dict)

    @property
    def is_successful(self) -> bool:
        """Returns True if the pipeline completed without critical errors."""
        return len(self.errors) == 0
