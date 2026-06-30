"""
src/utils/logger.py
====================
Centralized logging + reproducibility seeding utility used by every
VisionIR module.

Why a dedicated logger module?
-------------------------------
A research pipeline with three deep learning sub-systems (Real-ESRGAN,
SegFormer, Pix2PixHD) generates a large volume of training/validation
telemetry. Centralizing logger construction guarantees:

    1. Every module logs in the same format, to the same rotating files,
       so issues spanning modules (e.g. an enhancement artifact propagating
       into bad segmentation) can be traced from one combined log stream.
    2. TensorBoard / Weights & Biases initialization is handled in exactly
       one place, preventing duplicate run directories or double-init bugs.
    3. RNG seeding (Python random, NumPy, Torch CPU/CUDA) is centralized so
       that "seed: 42" in base_config.yaml deterministically reproduces a
       full run end-to-end (subject to cuDNN non-determinism flags).
"""

from __future__ import annotations

import logging
import logging.config
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml


def setup_logging(logging_config_path: str = "configs/logging_config.yaml") -> None:
    """
    Initialize Python logging from the project's dictConfig YAML.
    Creates the `logs/` directory if it does not already exist (the rotating
    file handlers will fail to open otherwise).
    """
    Path("logs").mkdir(parents=True, exist_ok=True)

    if os.path.exists(logging_config_path):
        with open(logging_config_path, "r", encoding="utf-8") as f:
            log_cfg = yaml.safe_load(f)
        logging.config.dictConfig(log_cfg)
    else:
        # Fallback minimal config if the YAML is missing.
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        )


def get_logger(name: str) -> logging.Logger:
    """
    Retrieve a module-scoped logger, e.g. get_logger("visionir.esrgan").
    Falls back gracefully to a console-only logger if setup_logging() was
    never called (useful in notebooks / ad-hoc scripts).
    """
    logger = logging.getLogger(name)
    if not logger.handlers and not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)
    return logger


def set_global_seed(seed: int = 42, deterministic: bool = False) -> None:
    """
    Seed Python's `random`, NumPy, and PyTorch (CPU + all CUDA devices) for
    reproducibility.

    Parameters
    ----------
    seed : int
        The RNG seed (from base_config.yaml -> project.seed).
    deterministic : bool
        If True, forces cuDNN into deterministic mode (`torch.backends.cudnn
        .deterministic = True`, `benchmark = False`). This sacrifices
        throughput for bit-exact reproducibility and is normally only
        enabled for debugging or final ablation reporting, not for
        large-scale training where cuDNN's autotuned (benchmark=True)
        algorithms give a meaningful speedup.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_tensorboard_writer(log_dir: str, run_name: Optional[str] = None):
    """
    Lazily construct a torch.utils.tensorboard SummaryWriter. Imported here
    (rather than at module top) so that environments without tensorboard
    installed don't fail importing src.utils.logger at all.
    """
    from torch.utils.tensorboard import SummaryWriter

    full_dir = os.path.join(log_dir, run_name) if run_name else log_dir
    Path(full_dir).mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=full_dir)
