"""
Unified Orchestration for VisionIR Model Training.
"""

from typing import Dict, Any

from src.utils.logger import get_logger
from src.data.dataloader import build_enhancement_dataloaders as create_dataloaders
from src.pipeline.pipeline_manager import PipelineManager

# Import specific trainers
from src.enhancement.trainer import EnhancementTrainer
from src.enhancement.model import EnhancementModel
from src.enhancement.generator import RRDBNet
from src.enhancement.model import UNetDiscriminatorSN

from src.segmentation.trainer import SegmentationTrainer
from src.segmentation.model import VisionIRSegFormer
from src.segmentation.dataset import SegFormerDatasetWrapper

from src.colorization.trainer import ColorizationTrainer
from src.colorization.model import ColorizationModelWrapper

from src.semantic_consistency.trainer import SemanticConsistencyTrainer


class PipelineTrainer:
    """Manages coordinated training across isolated architectural modules."""

    def __init__(self, config: Dict[str, Any], manager: PipelineManager):
        self.logger = get_logger("PipelineTrainer")
        self.config = config
        self.manager = manager
        self.device = manager.device

        self.logger.info("Initializing Dataloaders...")
        self.loaders = create_dataloaders(config.get("data"))

    def train_enhancement(self) -> None:
        """Trains the Real-ESRGAN Enhancement module."""
        self.logger.info("--- Starting Enhancement Training ---")
        cfg = self.config.get("enhancement", {})
        gen = RRDBNet(num_in_ch=1, num_out_ch=1, scale=cfg.get("scale", 4))
        disc = UNetDiscriminatorSN(num_in_ch=1)
        model = EnhancementModel(gen, disc)

        trainer = EnhancementTrainer(model, self.loaders, cfg, self.device)
        trainer.run()

    def train_segmentation(self) -> None:
        """Trains the SegFormer Segmentation module."""
        self.logger.info("--- Starting Segmentation Training ---")
        cfg = self.config.get("segmentation", {})

        # Wrap dataloaders for SegFormer HuggingFace formatting
        train_loader = self.loaders["train"]
        val_loader = self.loaders["val"]
        train_loader.dataset = SegFormerDatasetWrapper(train_loader.dataset)
        val_loader.dataset = SegFormerDatasetWrapper(val_loader.dataset)

        model = VisionIRSegFormer(num_classes=cfg.get("num_classes", 6))
        trainer = SegmentationTrainer(model, train_loader, val_loader, cfg, self.device)
        trainer.train()

    def train_colorization(self) -> None:
        """Trains the Pix2PixHD Colorization module."""
        self.logger.info("--- Starting Colorization Training ---")
        cfg = self.config.get("colorization", {})
        wrapper = ColorizationModelWrapper(device=str(self.device))

        trainer = ColorizationTrainer(
            wrapper, self.loaders["train"], self.loaders["val"], cfg
        )
        trainer.execute_pipeline()

    def train_semantic_consistency(self) -> None:
        """Fine-tunes the generator utilizing the frozen semantic engine."""
        self.logger.info("--- Starting Semantic Consistency Fine-Tuning ---")
        cfg = self.config.get("semantic_consistency", {})

        # Load necessary models via Manager
        self.manager.load_semantic_engine()
        engine = self.manager.get_model("semantic_engine")

        trainer = SemanticConsistencyTrainer(
            engine, self.loaders["train"], self.loaders["val"], cfg
        )
        trainer.run()

    def train_all(self) -> None:
        """Sequential end-to-end training (Extreme Compute Required)."""
        self.train_enhancement()
        self.train_segmentation()
        self.train_colorization()
        self.train_semantic_consistency()
        self.logger.info("All VisionIR Modules Trained Successfully.")
