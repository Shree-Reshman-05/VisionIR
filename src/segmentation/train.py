"""
CLI entry point to launch segmentation model training.
"""

import argparse
import torch
import sys

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.data.dataloader import build_colorization_dataloaders as create_dataloaders
from src.segmentation.dataset import SegFormerDatasetWrapper
from src.segmentation.model import VisionIRSegFormer
from src.segmentation.trainer import SegmentationTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train VisionIR SegFormer")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger = get_logger("TrainSegmentation")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Initializing segmentation pipeline on {device}")

    # 1. Load base DataLoaders from existing pipeline
    # Expected to return dict or tuple: train_loader, val_loader
    data_cfg = config.get("data", {})
    mask_dir = data_cfg.get("mask_dir", "data/masks")
    num_classes = config.get("segmentation", {}).get("num_classes", 6)
    base_loaders = create_dataloaders(
        data_cfg, mask_dir=mask_dir, num_classes=num_classes
    )
    train_loader = base_loaders["train"]
    val_loader = base_loaders["val"]

    # 2. Wrap datasets for SegFormer compatibility if necessary.
    # We dynamically swap the dataset inside the dataloader.
    train_loader.dataset = SegFormerDatasetWrapper(train_loader.dataset)
    val_loader.dataset = SegFormerDatasetWrapper(val_loader.dataset)

    # 3. Model initialization
    model_config = config.get("segmentation", {})
    model = VisionIRSegFormer(
        num_classes=6,
        in_channels=model_config.get("in_channels", 3),
        model_size=model_config.get("model_size", "b0"),
        pretrained=model_config.get("pretrained", True),
    )

    # 4. Trainer Initialization and Execution
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.get("training", {}),
        device=device,
    )

    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.warning("Training forcibly interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise e


if __name__ == "__main__":
    main()
