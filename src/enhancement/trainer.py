"""
Trainer class for the Enhancement Module.
Integrates Generator, Discriminator, Optimizers, and logs results.
"""

import os
import torch
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any

from src.utils.logger import get_logger
from src.utils.checkpoint import save_checkpoint
from src.enhancement.model import EnhancementModel
from src.enhancement.losses import PerceptualLoss, GANLoss
from src.enhancement.metrics import calculate_psnr, calculate_ssim


class EnhancementTrainer:
    """
    Trainer for the Real-ESRGAN Model handling Mixed Precision (AMP).
    """

    def __init__(
        self,
        model: EnhancementModel,
        dataloaders: Dict[str, torch.utils.data.DataLoader],
        config: Dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = dataloaders["train"]
        self.val_loader = dataloaders["val"]
        self.config = config
        self.device = device
        self.logger = get_logger("EnhancementTrainer")

        # Loss Configuration
        self.l1_loss = torch.nn.L1Loss().to(device)
        self.perceptual_loss = PerceptualLoss(device).to(device)
        self.gan_loss = GANLoss().to(device)

        # Loss Weights
        self.weight_l1 = config.get("weight_l1", 1.0)
        self.weight_perceptual = config.get("weight_perceptual", 1.0)
        self.weight_gan = config.get("weight_gan", 0.1)

        # Optimizers
        lr_g = config.get("lr_g", 1e-4)
        lr_d = config.get("lr_d", 1e-4)
        self.opt_g = torch.optim.Adam(
            self.model.generator.parameters(), lr=lr_g, betas=(0.9, 0.999)
        )
        self.opt_d = torch.optim.Adam(
            self.model.discriminator.parameters(), lr=lr_d, betas=(0.9, 0.999)
        )

        # Mixed Precision Scalers
        self.scaler_g = torch.cuda.amp.GradScaler()
        self.scaler_d = torch.cuda.amp.GradScaler()

        # TensorBoard
        self.tb_writer = SummaryWriter(log_dir=config.get("log_dir", "./logs"))

        self.start_epoch = 0
        self.epochs = config.get("epochs", 100)
        self.save_dir = config.get("save_dir", "./checkpoints")
        os.makedirs(self.save_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> None:
        """Trains the model for one epoch."""
        self.model.generator.train()
        self.model.discriminator.train()

        total_loss_g = 0.0
        total_loss_d = 0.0

        for batch_idx, data in enumerate(self.train_loader):
            hr_img = data["ir"].to(self.device)
            scale = self.config.get("scale", 4)
            lr_img = torch.nn.functional.interpolate(
                hr_img, scale_factor=1.0 / scale, mode="bicubic", align_corners=False
            )

            # ---------------------
            # Train Discriminator
            # ---------------------
            self.opt_d.zero_grad()
            with torch.cuda.amp.autocast():
                sr_img = self.model.generator(lr_img)
                real_pred = self.model.discriminator(hr_img)
                fake_pred = self.model.discriminator(sr_img.detach())

                l_d_real = self.gan_loss(real_pred, True)
                l_d_fake = self.gan_loss(fake_pred, False)
                loss_d = l_d_real + l_d_fake

            self.scaler_d.scale(loss_d).backward()
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()

            # ---------------------
            # Train Generator
            # ---------------------
            self.opt_g.zero_grad()
            with torch.cuda.amp.autocast():
                fake_pred = self.model.discriminator(sr_img)

                l_g_gan = self.gan_loss(fake_pred, True)
                l_g_l1 = self.l1_loss(sr_img, hr_img)
                l_g_perceptual = self.perceptual_loss(sr_img, hr_img)

                loss_g = (
                    (self.weight_l1 * l_g_l1)
                    + (self.weight_perceptual * l_g_perceptual)
                    + (self.weight_gan * l_g_gan)
                )

            self.scaler_g.scale(loss_g).backward()
            self.scaler_g.step(self.opt_g)
            self.scaler_g.update()

            total_loss_g += loss_g.item()
            total_loss_d += loss_d.item()

            if batch_idx % self.config.get("log_freq", 50) == 0:
                self.logger.info(
                    f"Epoch [{epoch}/{self.epochs}] Batch [{batch_idx}/{len(self.train_loader)}] "
                    f"Loss_G: {loss_g.item():.4f} Loss_D: {loss_d.item():.4f}"
                )

        # Log epoch averages
        self.tb_writer.add_scalar(
            "Train/Loss_G", total_loss_g / len(self.train_loader), epoch
        )
        self.tb_writer.add_scalar(
            "Train/Loss_D", total_loss_d / len(self.train_loader), epoch
        )

    @torch.no_grad()
    def validate(self, epoch: int) -> float:
        """Runs validation and calculates PSNR/SSIM."""
        self.model.generator.eval()
        total_psnr = 0.0
        total_ssim = 0.0

        for data in self.val_loader:
            hr_img = data["ir"].to(self.device)
            scale = self.config.get("scale", 4)
            lr_img = torch.nn.functional.interpolate(
                hr_img, scale_factor=1.0 / scale, mode="bicubic", align_corners=False
            )

            sr_img = self.model.generator(lr_img)

            # Clip values for metric calculation
            sr_img = torch.clamp(sr_img, 0, 1)
            hr_img = torch.clamp(hr_img, 0, 1)

            total_psnr += calculate_psnr(sr_img, hr_img)
            total_ssim += calculate_ssim(sr_img, hr_img)

        avg_psnr = total_psnr / len(self.val_loader)
        avg_ssim = total_ssim / len(self.val_loader)

        self.logger.info(
            f"Validation Epoch {epoch} - PSNR: {avg_psnr:.4f}, SSIM: {avg_ssim:.4f}"
        )
        self.tb_writer.add_scalar("Val/PSNR", avg_psnr, epoch)
        self.tb_writer.add_scalar("Val/SSIM", avg_ssim, epoch)

        return avg_psnr

    def run(self) -> None:
        """Main training loop."""
        self.logger.info("Starting Enhancement Training...")
        best_psnr = 0.0

        for epoch in range(self.start_epoch, self.epochs):
            self.train_epoch(epoch)
            val_psnr = self.validate(epoch)

            # Checkpoint management (from existing utils)
            is_best = val_psnr > best_psnr
            if is_best:
                best_psnr = val_psnr

            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict_G": self.model.generator.state_dict(),
                    "state_dict_D": self.model.discriminator.state_dict(),
                    "optimizer_G": self.opt_g.state_dict(),
                    "optimizer_D": self.opt_d.state_dict(),
                    "best_psnr": best_psnr,
                },
                is_best,
                self.save_dir,
            )

        self.logger.info("Enhancement Training Completed.")
        self.tb_writer.close()
