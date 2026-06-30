"""
Execution script to start the Enhancement Module training pipeline.
"""

import argparse
import torch

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.data.dataloader import build_enhancement_dataloaders as get_dataloaders
from src.enhancement.generator import RRDBNet
from src.enhancement.model import UNetDiscriminatorSN, EnhancementModel
from src.enhancement.trainer import EnhancementTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train VisionIR Enhancement Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load Configurations (Existing Module)
    config = load_config(args.config)
    logger = get_logger("TrainEnhancement")

    # 2. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 3. Load Data (Existing Module)
    # Assumes get_dataloaders returns a dict {'train': DataLoader, 'val': DataLoader}
    dataloaders = get_dataloaders(config["data"])
    logger.info("Dataloaders initialized.")

    # 4. Initialize Models
    scale = config["enhancement"].get("scale", 4)
    generator = RRDBNet(num_in_ch=1, num_out_ch=1, scale=scale)
    discriminator = UNetDiscriminatorSN(num_in_ch=1)

    model = EnhancementModel(generator, discriminator)
    logger.info("Real-ESRGAN Architecture initialized.")

    # 5. Initialize Trainer
    trainer = EnhancementTrainer(
        model=model,
        dataloaders=dataloaders,
        config=config["enhancement"],
        device=device,
    )

    # 6. Start Training
    try:
        trainer.run()
    except KeyboardInterrupt:
        logger.warning("Training forcefully interrupted by user.")
    except Exception as e:
        logger.error(f"Training failed with error: {str(e)}")
        raise e


if __name__ == "__main__":
    main()
