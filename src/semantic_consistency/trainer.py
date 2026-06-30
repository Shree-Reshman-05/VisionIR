"""
Training Loop orchestrating Semantic Feedback integration into Pix2PixHD.
"""

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.utils.logger import get_logger
from src.utils.checkpoint import save_checkpoint
from src.semantic_consistency.semantic_engine import SemanticConsistencyEngine
from src.semantic_consistency.semantic_loss import CompositeSemanticLoss
from src.semantic_consistency.metrics import SemanticConsistencyMetrics


class SemanticConsistencyTrainer:
    """
    Fine-tunes the Pix2PixHD Colorization generator utilizing gradients
    propagated through a frozen SegFormer model to enforce strict spatial semantics.
    """

    def __init__(
        self,
        engine: SemanticConsistencyEngine,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
    ):
        self.logger = get_logger("SemanticTrainer")
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.engine = engine.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Losses
        self.semantic_criterion = CompositeSemanticLoss(
            w_ce=config.get("weight_ce", 1.0),
            w_dice=config.get("weight_dice", 1.0),
            w_boundary=config.get("weight_boundary", 2.0),
        ).to(self.device)

        # Only optimizing the generator in this phase
        self.optimizer_g = torch.optim.AdamW(
            self.engine.generator.parameters(),
            lr=config.get("learning_rate", 1e-4),
            weight_decay=1e-4,
        )

        self.scaler = torch.amp.GradScaler("cuda", enabled=config.get("use_amp", True))
        self.metrics_tracker = SemanticConsistencyMetrics()

        self.tb_writer = SummaryWriter(
            log_dir=config.get("log_dir", "./logs/semantic_consistency")
        )
        self.epochs = config.get("epochs", 50)
        self.best_preservation = 0.0

    def train_epoch(self, epoch: int) -> float:
        """Executes one epoch of semantic alignment training."""
        self.engine.generator.train()
        total_loss = 0.0

        for batch_idx, batch in enumerate(self.train_loader):
            enhanced_ir = batch["ir"].to(self.device)
            mask_orig = batch["mask"].to(self.device)

            self.optimizer_g.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.config.get("use_amp", True)):
                # Forward through full loop
                _, pred_logits, _ = self.engine(enhanced_ir, mask_orig)

                # Compute semantic divergence penalty
                semantic_loss = self.semantic_criterion(pred_logits, mask_orig)

            self.scaler.scale(semantic_loss).backward()

            # Gradient clipping for stability
            self.scaler.unscale_(self.optimizer_g)
            torch.nn.utils.clip_grad_norm_(
                self.engine.generator.parameters(), max_norm=1.0
            )

            self.scaler.step(self.optimizer_g)
            self.scaler.update()

            total_loss += semantic_loss.item()

            if batch_idx % self.config.get("log_freq", 10) == 0:
                self.logger.info(
                    f"Train [Epoch {epoch} | Batch {batch_idx}] Semantic Loss: {semantic_loss.item():.4f}"
                )

        avg_loss = total_loss / len(self.train_loader)
        self.tb_writer.add_scalar("Train/Semantic_Loss", avg_loss, epoch)
        return avg_loss

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """Evaluates hallucination and preservation percentages."""
        self.engine.generator.eval()
        self.metrics_tracker.reset()
        val_loss = 0.0

        for batch in self.val_loader:
            enhanced_ir = batch["ir"].to(self.device)
            mask_orig = batch["mask"].to(self.device)

            _, pred_logits, pred_mask = self.engine(enhanced_ir, mask_orig)
            loss = self.semantic_criterion(pred_logits, mask_orig)
            val_loss += loss.item()

            self.metrics_tracker.update(mask_orig, pred_mask)

        metrics = self.metrics_tracker.compute()
        avg_loss = val_loss / len(self.val_loader)

        self.logger.info(
            f"Validation Epoch {epoch}: Loss = {avg_loss:.4f} | Preservation = {metrics['Object_Preservation_%']:.2f}% | Hallucination = {metrics['Hallucination_%']:.2f}%"
        )

        self.tb_writer.add_scalar("Val/Semantic_Loss", avg_loss, epoch)
        for k, v in metrics.items():
            self.tb_writer.add_scalar(f"Metrics/{k}", v, epoch)

        return metrics

    def run(self) -> None:
        """Main training entrypoint."""
        self.logger.info("Initializing Semantic Consistency Fine-Tuning Phase...")

        for epoch in range(self.epochs):
            self.train_epoch(epoch)
            metrics = self.validate(epoch)

            current_preservation = metrics["Object_Preservation_%"]
            is_best = current_preservation > self.best_preservation

            if is_best:
                self.best_preservation = current_preservation
                self.logger.info(
                    f"New Best Object Preservation: {self.best_preservation:.2f}%"
                )

            # Use existing checkpoint manager from src.utils
            save_checkpoint(
                {
                    "epoch": epoch,
                    "gen_state": self.engine.generator.state_dict(),
                    "optimizer_g": self.optimizer_g.state_dict(),
                    "metrics": metrics,
                },
                is_best=is_best,
                checkpoint_dir=self.config.get(
                    "checkpoint_dir", "./checkpoints/semantic"
                ),
            )

        self.tb_writer.close()
        self.logger.info("Semantic Consistency Phase Complete.")
