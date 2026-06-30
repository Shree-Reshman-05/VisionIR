"""
Abstract base class defining the standard interface for VisionIR object detectors.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Any, Dict, List, Union
import torch


class BaseDetector(ABC):
    """
    Abstract interface guaranteeing standard model operations across different
    detection backends.
    """

    @abstractmethod
    def load_model(self, weights_path: str) -> None:
        """Loads weights into the model architecture."""

    @abstractmethod
    def train(self, data_yaml: str, epochs: int, imgsz: int, **kwargs) -> Any:
        """Executes the training loop."""

    @abstractmethod
    def predict(
        self, image: Union[np.ndarray, torch.Tensor, str], conf: float
    ) -> List[Dict[str, Any]]:
        """
        Runs inference on an image.
        Must return a standardized list of dicts:
        [{'bbox': [x1, y1, x2, y2], 'conf': float, 'class_id': int, 'class_name': str}]
        """
