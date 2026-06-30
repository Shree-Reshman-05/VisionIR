"""
Orchestrates the training and validation loops for Pix2PixHD Colorization.
"""

import torch
import time
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import wandb
from typing import Dict, Any, Tuple

from src.utils.logger import get_logger
from src.utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
)  # Reuses existing components
from src.colorization.model import ColorizationModelWrapper
from src.colorization.losses import Pix2PixHDLossContainer
from src.colorization.utils import convert_mask_to_onehot, weights_init
from src.colorization.metrics import ColorizationMetricsTracker


class ColorizationTrainer:
    """Manages the model lifecycle, including checkpoint management, optimization steps, and validation routines."""

    def __init__(
        self,
        model_wrapper: ColorizationModelWrapper,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
    ) -> None:
        self.logger = get_logger("ColorizationTrainer")
        self.cfg = config
        self.device = model_wrapper.device

        self.wrapper = model_wrapper
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.loss_engine = Pix2PixHDLossContainer(self.device)

        # Initialize optimizers
        self.opt_g = torch.optim.AdamW(
            self.wrapper.gen.parameters(),
            lr=self.cfg.get("lr_g", 2e-4),
            betas=(0.5, 0.999),
        )
        self.opt_d = torch.optim.AdamW(
            self.wrapper.disc.parameters(),
            lr=self.cfg.get("lr_d", 2e-4),
            betas=(0.5, 0.999),
        )

        # Learning Rate Schedulers
        self.sched_g = torch.optim.lr_scheduler.StepLR(
            self.opt_g, step_size=self.cfg.get("step_size", 30), gamma=0.5
        )
        self.sched_d = torch.optim.lr_scheduler.StepLR(
            self.opt_d, step_size=self.cfg.get("step_size", 30), gamma=0.5
        )

        # Apply default initialization weights
        self.wrapper.gen.apply(weights_init)
        self.wrapper.disc.apply(weights_init)

        # Mixed Precision Setup
        self.scaler_g = torch.amp.GradScaler(
            "cuda", enabled=self.cfg.get("use_amp", True)
        )
        self.scaler_d = torch.amp.GradScaler(
            "cuda", enabled=self.cfg.get("use_amp", True)
        )

        self.tb_writer = SummaryWriter(
            log_dir=self.cfg.get("log_dir", "./logs/colorization")
        )

        if self.cfg.get("use_wandb", False):
            wandb.init(project="VisionIR-Colorization", config=self.cfg)

        self.start_epoch = 0
        self.epochs = self.cfg.get("epochs", 100)
        self.best_psnr = 0.0

    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        self.wrapper.train_mode()
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0

        for idx, batch in enumerate(self.train_loader):
            # Inputs: Enhanced IR [B, 1, H, W], Target RGB [B, 3, H, W], Semantic Mask [B, H, W]
            enhanced_ir = batch["ir"].to(self.device)
            target_rgb = batch["rgb"].to(self.device)
            semantic_mask = batch["mask"].to(self.device)

            # Convert mask to One-Hot representation
            one_hot_mask = convert_mask_to_onehot(semantic_mask, num_classes=6)
            condition = torch.cat([enhanced_ir, one_hot_mask], dim=1)

            # --------------------------
            # 1. Train Discriminator
            # --------------------------
            self.opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.cfg.get("use_amp", True)):
                # Generate synthetic output
                syn_rgb = self.wrapper.gen(enhanced_ir, one_hot_mask)

                # Discriminator evaluation on real and fake inputs
                real_disc_out = self.wrapper.disc(condition, target_rgb)
                fake_disc_out = self.wrapper.disc(condition, syn_rgb.detach())

                loss_d_real = self.loss_engine.compute_discriminator_loss(
                    real_disc_out, is_real=True
                )
                loss_d_fake = self.loss_engine.compute_discriminator_loss(
                    fake_disc_out, is_real=False
                )
                loss_d = 0.5 * (loss_d_real + loss_d_fake)

            self.scaler_d.scale(loss_d).backward()
            if self.cfg.get("clip_grad", True):
                self.scaler_d.unscale_(self.opt_d)
                torch.nn.utils.clip_grad_norm_(
                    self.wrapper.disc.parameters(), max_norm=1.0
                )
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()

            # --------------------------
            # 2. Train Generator
            # --------------------------
            self.opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.cfg.get("use_amp", True)):
                fake_disc_out_g = self.wrapper.disc(condition, syn_rgb)
                real_disc_out_g = self.wrapper.disc(condition, target_rgb)

                # Composite loss computation
                loss_g_gan = self.loss_engine.compute_generator_adversarial_loss(
                    fake_disc_out_g
                )
                loss_g_fm = self.loss_engine.compute_feature_matching_loss(
                    real_disc_out_g, fake_disc_out_g
                )
                loss_g_perceptual = self.loss_engine.compute_perceptual_loss(
                    syn_rgb, target_rgb
                )
                loss_g_color = self.loss_engine.color_loss(syn_rgb, target_rgb)

                loss_g = (
                    (self.cfg.get("w_gan", 1.0) * loss_g_gan)
                    + (self.cfg.get("w_fm", 10.0) * loss_g_fm)
                    + (self.cfg.get("w_vgg", 10.0) * loss_g_perceptual)
                    + (self.cfg.get("w_color", 5.0) * loss_g_color)
                )

            self.scaler_g.scale(loss_g).backward()
            if self.cfg.get("clip_grad", True):
                self.scaler_g.unscale_(self.opt_g)
                torch.nn.utils.clip_grad_norm_(
                    self.wrapper.gen.parameters(), max_norm=1.0
                )
            self.scaler_g.step(self.opt_g)
            self.scaler_g.update()

            epoch_g_loss += loss_g.item()
            epoch_d_loss += loss_d.item()

        # Update learning rate schedules
        self.sched_g.step()
        self.sched_d.step()

        return epoch_g_loss / len(self.train_loader), epoch_d_loss / len(
            self.train_loader
        )

    @torch.no_grad()
    def validate(self) -> float:
        self.wrapper.eval_mode()
        total_psnr = 0.0

        for batch in self.val_loader:
            enhanced_ir = batch["ir"].to(self.device)
            target_rgb = batch["rgb"].to(self.device)
            mask = batch["mask"].to(self.device)

            one_hot_mask = convert_mask_to_onehot(mask, num_classes=6)
            start_time = time.time()
            syn_rgb = self.wrapper.gen(enhanced_ir, one_hot_mask)

            metrics = ColorizationMetricsTracker.evaluate_batch(
                syn_rgb, target_rgb, start_time
            )
            total_psnr += metrics["PSNR"]

        return total_psnr / len(self.val_loader)

    def execute_pipeline(self) -> None:
        """Runs the complete training loop across the configured number of epochs."""
        self.logger.info(
            "Starting Colorization Module Pipeline via Pix2PixHD Architecture..."
        )
        for epoch in range(self.start_epoch, self.epochs):
            g_loss, d_loss = self.train_epoch(epoch)
            avg_psnr = self.validate()

            self.logger.info(
                f"Epoch: [{epoch}/{self.epochs}] Gen Loss: {g_loss:.4f} Disc Loss: {d_loss:.4f} PSNR Val: {avg_psnr:.2f}dB"
            )

            # Save updates to Tensorboard and W&B logs
            self.tb_writer.add_scalar("Loss/Generator", g_loss, epoch)
            self.tb_writer.add_scalar("Loss/Discriminator", d_loss, epoch)
            self.tb_writer.add_scalar("Metrics/PSNR", avg_psnr, epoch)

            if self.cfg.get("use_wandb", False):
                wandb.log(
                    {
                        "epoch": epoch,
                        "g_loss": g_loss,
                        "d_loss": d_loss,
                        "val_psnr": avg_psnr,
                    }
                )

            # Checkpoint Management using the project's existing utility functions
            is_best = avg_psnr > self.best_psnr
            if is_best:
                self.best_psnr = avg_psnr

            save_checkpoint(
                {
                    "epoch": epoch,
                    "gen_state": self.wrapper.gen.state_dict(),
                    "disc_state": self.wrapper.disc.state_dict(),
                    "opt_g": self.opt_g.state_dict(),
                    "opt_d": self.opt_d.state_dict(),
                    "best_psnr": self.best_psnr,
                },
                is_best=is_best,
                checkpoint_dir=self.cfg.get("checkpoint_dir", "./checkpoints"),
            )

        self.tb_writer.close()
