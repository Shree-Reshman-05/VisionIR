"""
src/utils/checkpoint.py
========================
Generic checkpoint save/load utility shared by all three training modules
(Real-ESRGAN, SegFormer, Pix2PixHD).

Design rationale
-----------------
Each of the three models has a different internal structure (single
generator+discriminator for ESRGAN, a single encoder-decoder for SegFormer,
generator+multi-scale-discriminator for Pix2PixHD), but they all need the
same operational guarantees:

    * Resume training exactly where it left off (model weights, optimizer
      state, scheduler state, epoch counter, best-metric tracking).
    * Keep the single "best" checkpoint (by a monitored validation metric)
      separate from the rolling "latest" checkpoint, so a crashed/overfit
      late-stage run never overwrites the best-performing weights.
    * Store an EMA (exponential moving average) shadow copy of generator
      weights when applicable (Real-ESRGAN, Pix2PixHD), since EMA weights
      are typically used for final inference because they reduce GAN
      training noise/oscillation.

A single `CheckpointManager` class implements this once, and every
train.py simply instantiates it with the correct output directory.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch


class CheckpointManager:
    """
    Handles saving/loading/resuming PyTorch training state in a uniform way.

    Attributes
    ----------
    checkpoint_dir : str
        Directory where checkpoints are written.
    monitor_mode : str
        "min" or "max" — whether a lower or higher `monitor` metric is better.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        monitor_mode: str = "min",
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        assert monitor_mode in ("min", "max")
        self.monitor_mode = monitor_mode
        self._best_metric: Optional[float] = None

    # ------------------------------------------------------------------ #
    # Saving
    # ------------------------------------------------------------------ #
    def save(
        self,
        state: Dict[str, Any],
        epoch: int,
        metric_value: Optional[float] = None,
        filename_prefix: str = "checkpoint",
    ) -> Dict[str, str]:
        """
        Save a training state dict to:
            {checkpoint_dir}/{prefix}_latest.pth        (always overwritten)
            {checkpoint_dir}/{prefix}_epoch_{epoch}.pth  (periodic snapshot)
            {checkpoint_dir}/{prefix}_best.pth           (only if metric improved)

        `state` is expected to contain whatever the caller needs to fully
        resume training, e.g.:
            {
                "epoch": epoch,
                "generator_state_dict": generator.state_dict(),
                "discriminator_state_dict": discriminator.state_dict(),
                "optimizer_g_state_dict": opt_g.state_dict(),
                "optimizer_d_state_dict": opt_d.state_dict(),
                "scheduler_g_state_dict": sched_g.state_dict(),
                "ema_state_dict": ema_model.state_dict(),   # optional
                "best_metric": self._best_metric,
            }

        Returns a dict of the paths written, for logging.
        """
        state = dict(state)
        state["epoch"] = epoch

        written = {}

        latest_path = self.checkpoint_dir / f"{filename_prefix}_latest.pth"
        torch.save(state, latest_path)
        written["latest"] = str(latest_path)

        epoch_path = self.checkpoint_dir / f"{filename_prefix}_epoch_{epoch}.pth"
        torch.save(state, epoch_path)
        written["epoch"] = str(epoch_path)

        if metric_value is not None:
            is_best = self._is_better(metric_value)
            if is_best:
                self._best_metric = metric_value
                best_path = self.checkpoint_dir / f"{filename_prefix}_best.pth"
                shutil.copyfile(epoch_path, best_path)
                written["best"] = str(best_path)

        return written

    def _is_better(self, metric_value: float) -> bool:
        if self._best_metric is None:
            return True
        if self.monitor_mode == "min":
            return metric_value < self._best_metric
        return metric_value > self._best_metric

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load(
        self,
        filename_prefix: str = "checkpoint",
        which: str = "latest",
        map_location: str = "cpu",
    ) -> Optional[Dict[str, Any]]:
        """
        Load a checkpoint dict. `which` is one of {"latest", "best"} or an
        explicit epoch number (int/str), e.g. which=50 loads
        {prefix}_epoch_50.pth.

        Returns None if no checkpoint exists at the requested path (callers
        should treat this as "train from scratch").
        """
        if which in ("latest", "best"):
            path = self.checkpoint_dir / f"{filename_prefix}_{which}.pth"
        else:
            path = self.checkpoint_dir / f"{filename_prefix}_epoch_{which}.pth"

        if not path.exists():
            return None

        return torch.load(path, map_location=map_location)

    def latest_epoch(self, filename_prefix: str = "checkpoint") -> int:
        """Scan the checkpoint directory and return the highest saved epoch
        number, or 0 if no checkpoints exist. Useful for auto-resume logic."""
        max_epoch = 0
        for f in self.checkpoint_dir.glob(f"{filename_prefix}_epoch_*.pth"):
            try:
                ep = int(f.stem.split("_")[-1])
                max_epoch = max(max_epoch, ep)
            except ValueError:
                continue
        return max_epoch


def save_checkpoint(
    state: dict, is_best: bool, save_dir: str, filename: str = "checkpoint.pth"
) -> None:
    """Standalone wrapper to save training checkpoint, matching the Enhancement module expectation."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    filepath = save_path / filename
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, save_path / "best_checkpoint.pth")


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    """Standalone wrapper to load checkpoint from path, matching the Enhancement module expectation."""
    return torch.load(path, map_location=map_location)
