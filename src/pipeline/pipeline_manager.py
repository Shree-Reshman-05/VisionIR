"""
Resource and Model Manager for the VisionIR ecosystem.
"""

import torch
from typing import Dict, Any

from src.utils.logger import get_logger
from src.utils.config import ConfigDict  # Assumes existing config structure

# Import Interface Wrappers from modules
from src.enhancement.inference import EnhancementInference
from src.segmentation.inference import SegmentationInference
from src.colorization.inference import ColorizationInferencePipeline
from src.detection.inference import DetectionInference
from src.detection.comparison import DetectionModalityComparator
from src.semantic_consistency.semantic_engine import SemanticConsistencyEngine
from src.semantic_consistency.metrics import SemanticConsistencyMetrics


class PipelineManager:
    """
    Initializes and manages the lifecycles of all AI models in the VisionIR framework.
    """

    def __init__(self, config: Dict[str, Any], device: str = None):
        self.logger = get_logger("PipelineManager")
        self.config = config
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.logger.info(f"Initializing VisionIR Pipeline Manager on {self.device}...")

        # Model Registry
        self.models = {
            "enhancement": None,
            "segmentation": None,
            "colorization": None,
            "detection": None,
            "semantic_engine": None,
            "detection_comparator": None,
        }
        self.metrics = {"semantic": None}

    def load_all_models(self) -> None:
        """Eagerly loads all models. Requires significant GPU memory."""
        self.load_enhancement()
        self.load_segmentation()
        self.load_colorization()
        self.load_semantic_engine()
        self.load_detection()
        self.logger.info("All VisionIR models successfully loaded into memory.")

    def load_enhancement(self) -> None:
        if not self.models["enhancement"]:
            cfg = self.config.get("enhancement", {})
            self.models["enhancement"] = EnhancementInference(
                model_path=cfg.get("weights"),
                device=self.device,
                scale=cfg.get("scale", 4),
            )

    def load_segmentation(self) -> None:
        if not self.models["segmentation"]:
            cfg = self.config.get("segmentation", {})
            self.models["segmentation"] = SegmentationInference(
                config=cfg, checkpoint_path=cfg.get("weights"), device=self.device
            )

    def load_colorization(self) -> None:
        if not self.models["colorization"]:
            cfg = self.config.get("colorization", {})
            self.models["colorization"] = ColorizationInferencePipeline(
                checkpoint_path=cfg.get("weights"), device=self.device
            )

    def load_semantic_engine(self) -> None:
        """Requires Colorization and Segmentation to be loaded."""
        if not self.models["semantic_engine"]:
            self.load_colorization()
            self.load_segmentation()
            self.models["semantic_engine"] = SemanticConsistencyEngine(
                generator=self.models["colorization"].gen,
                segformer=self.models["segmentation"].model,
                num_classes=self.config.get("segmentation", {}).get("num_classes", 6),
            ).to(self.device)
            self.metrics["semantic"] = SemanticConsistencyMetrics()

    def load_detection(self) -> None:
        if not self.models["detection"]:
            cfg = self.config.get("detection", {})
            det_inf = DetectionInference(
                weights_path=cfg.get("weights"), conf_threshold=cfg.get("conf", 0.25)
            )
            self.models["detection"] = det_inf

            # Initialize Comparator
            out_dir = self.config.get("evaluation", {}).get("output_dir", "./results")
            self.models["detection_comparator"] = DetectionModalityComparator(
                detector=det_inf.detector, output_dir=f"{out_dir}/detection_comparison"
            )

    def get_model(self, name: str) -> Any:
        """Safely retrieves a model, loading it dynamically if necessary."""
        if self.models.get(name) is None:
            load_func = getattr(self, f"load_{name}", None)
            if load_func:
                load_func()
            else:
                raise ValueError(
                    f"Model '{name}' is not registered in PipelineManager."
                )
        return self.models[name]
