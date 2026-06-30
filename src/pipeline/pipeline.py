"""
The Top-Level VisionIR API Facade.
"""

from typing import Union, List
import os

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.pipeline.pipeline_manager import PipelineManager
from src.pipeline.inference import PipelineInference
from src.pipeline.trainer import PipelineTrainer
from src.pipeline.utils import PipelineResult


class VisionIR:
    """
    Unified Application Interface for the entire VisionIR Ecosystem.
    """

    def __init__(self, config_path: str, device: str = None):
        self.logger = get_logger("VisionIR_API")
        self.config = load_config(config_path)

        # Initialize Core Managers
        self.manager = PipelineManager(self.config, device)
        self.inferencer = None
        self.trainer = None

        self.logger.info("VisionIR Ecosystem Online.")

    def _init_inference(self) -> None:
        if not self.inferencer:
            out_dir = self.config.get("pipeline", {}).get(
                "output_dir", "./visionir_outputs"
            )
            self.inferencer = PipelineInference(self.manager, out_dir)

    def _init_trainer(self) -> None:
        if not self.trainer:
            self.trainer = PipelineTrainer(self.config, self.manager)

    def process(self, path: str) -> Union[PipelineResult, List[PipelineResult]]:
        """
        Smart inference mapping. Determines if input is File, GeoTIFF, or Folder.
        """
        self._init_inference()
        self.logger.info(f"Processing Request for Path: {path}")

        if os.path.isdir(path):
            return self.inferencer.process_folder(path)
        elif path.lower().endswith((".tif", ".tiff")):
            return self.inferencer.process_geotiff(path)
        elif os.path.isfile(path):
            return self.inferencer.process_single_image(path)
        else:
            raise ValueError(f"Invalid path provided: {path}")

    def train(self, target: str = "all") -> None:
        """
        Routes training requests to the appropriate module.
        Valid targets: 'enhancement', 'segmentation', 'colorization', 'semantic', 'all'.
        """
        self._init_trainer()

        valid_targets = {
            "enhancement": self.trainer.train_enhancement,
            "segmentation": self.trainer.train_segmentation,
            "colorization": self.trainer.train_colorization,
            "semantic": self.trainer.train_semantic_consistency,
            "all": self.trainer.train_all,
        }

        if target not in valid_targets:
            raise ValueError(
                f"Invalid train target: '{target}'. Choose from {list(valid_targets.keys())}"
            )

        valid_targets[target]()
