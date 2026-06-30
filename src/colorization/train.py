"""
CLI execution driver script for training the colorization module.
"""

import argparse
from src.utils.config import load_config  # Reuses existing config component
from src.utils.logger import get_logger  # Reuses existing logging component
from src.data.dataloader import (
    build_colorization_dataloaders as create_dataloaders,
)  # Reuses existing data pipeline components
from src.colorization.model import ColorizationModelWrapper
from src.colorization.trainer import ColorizationTrainer


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionIR Colorization Pipeline Launch Pad"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    config = load_config(args.config)
    logger = get_logger("ColorizationTrainMain")

    logger.info("Initializing dataset loaders...")
    # Expected dictionary mapping keys: 'train', 'val'
    data_cfg = config.get("data", {})
    mask_dir = data_cfg.get("mask_dir", "data/masks")
    num_classes = config.get("colorization", {}).get("num_classes", 6)
    loaders = create_dataloaders(data_cfg, mask_dir=mask_dir, num_classes=num_classes)

    logger.info("Assembling structural GAN wrapper layers...")
    model_wrapper = ColorizationModelWrapper(
        num_classes=config.get("colorization", {}).get("num_classes", 6),
        num_scales=config.get("colorization", {}).get("num_scales", 3),
    )

    trainer = ColorizationTrainer(
        model_wrapper=model_wrapper,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        config=config.get("colorization", {}),
    )

    trainer.execute_pipeline()


if __name__ == "__main__":
    main()
