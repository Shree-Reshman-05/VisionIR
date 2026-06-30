"""
Training orchestrator for SegFormer model.
"""

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import wandb
from typing import Any

# Integrating with existing project infrastructure
from src.utils.logger import get_logger
from src.utils.checkpoint import CheckpointManager
from src.segmentation.model import VisionIRSegFormer
from src.segmentation.losses import CombinedSegmentationLoss
from src.segmentation.metrics import SegmentationMetrics


class SegmentationTrainer:
    """Manages the full training, validation, and evaluation lifecycle."""

    def __init__(
        self,
        model: VisionIRSegFormer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Any,  # Uses existing config dict
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = get_logger("SegmentationTrainer")

        # Load hyperparams
        self.epochs = config.get("epochs", 100)
        self.lr = config.get("learning_rate", 1e-4)
        self.weight_decay = config.get("weight_decay", 0.01)
        self.clip_grad_norm = config.get("clip_grad_norm", 1.0)
        self.patience = config.get("early_stopping_patience", 10)

        # Loss and Optimizer
        self.criterion = CombinedSegmentationLoss().to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=5, verbose=True
        )

        # Checkpoint manager from existing project
        self.checkpoint_manager = CheckpointManager(
            config.get("checkpoint_dir", "./checkpoints")
        )

        # Metrics & Logging
        self.metrics = SegmentationMetrics(
            num_classes=self.model.num_classes, device=device
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.get("use_amp", True))

        self.use_wandb = config.get("use_wandb", False)
        if self.use_wandb:
            wandb.init(project=config.get("wandb_project", "VisionIR"), config=config)
            wandb.watch(self.model, log="all")

        self.tb_writer = SummaryWriter(
            log_dir=config.get("log_dir", "./logs/segmentation")
        )

        self.best_miou = 0.0
        self.epochs_without_improvement = 0
        self.start_epoch = 0

        # Resume if specified
        resume_path = config.get("resume_checkpoint", None)
        if resume_path:
            self._resume_training(resume_path)

    def _resume_training(self, path: str) -> None:
        checkpoint = self.checkpoint_manager.load(path)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_miou = checkpoint["best_metric"]
        self.logger.info(
            f"Resumed training from epoch {self.start_epoch} with best mIoU: {self.best_miou:.4f}"
        )

    def train_epoch(self, epoch: int) -> float:
        """Executes one training epoch."""
        self.model.train()
        total_loss = 0.0

        for batch_idx, batch in enumerate(self.train_loader):
            pixel_values = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                outputs = self.model(pixel_values)
                logits = outputs["logits"]
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

            if batch_idx % self.config.get("log_interval", 10) == 0:
                self.logger.info(
                    f"Train Epoch: {epoch} [{batch_idx}/{len(self.train_loader)}] Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(self.train_loader)
        self.tb_writer.add_scalar("Train/Loss", avg_loss, epoch)
        if self.use_wandb:
            wandb.log({"train_loss": avg_loss, "epoch": epoch})

        return avg_loss

    @torch.no_grad()
    def validate(self, epoch: int) -> float:
        """Executes validation loop."""
        self.model.eval()
        self.metrics.reset()
        total_loss = 0.0

        for batch in self.val_loader:
            pixel_values = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = self.model(pixel_values)
            logits = outputs["logits"]

            loss = self.criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            self.metrics.update(preds, labels)

        avg_loss = total_loss / len(self.val_loader)
        metrics_res = self.metrics.compute()
        miou = metrics_res["mIoU"]

        self.logger.info(
            f"Validation Epoch: {epoch} - Loss: {avg_loss:.4f}, mIoU: {miou:.4f}, PixelAcc: {metrics_res['PixelAccuracy']:.4f}"
        )

        self.tb_writer.add_scalar("Val/Loss", avg_loss, epoch)
        self.tb_writer.add_scalar("Val/mIoU", miou, epoch)

        if self.use_wandb:
            wandb.log({"val_loss": avg_loss, "val_miou": miou, **metrics_res})

        self.scheduler.step(miou)
        return miou

    def train(self) -> None:
        """Main training loop with early stopping and checkpointing."""
        self.logger.info("Starting SegFormer Training Pipeline...")

        for epoch in range(self.start_epoch, self.epochs):
            self.train_epoch(epoch)
            val_miou = self.validate(epoch)

            is_best = val_miou > self.best_miou
            if is_best:
                self.best_miou = val_miou
                self.epochs_without_improvement = 0
                self.logger.info(
                    f"New best model found at epoch {epoch} with mIoU {self.best_miou:.4f}"
                )
            else:
                self.epochs_without_improvement += 1

            # Save Checkpoint
            state = {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "best_metric": self.best_miou,
            }
            self.checkpoint_manager.save(state, is_best=is_best, metric=val_miou)

            # Early Stopping
            if self.epochs_without_improvement >= self.patience:
                self.logger.info(f"Early stopping triggered after {epoch} epochs.")
                break

        self.tb_writer.close()
        if self.use_wandb:
            wandb.finish()
