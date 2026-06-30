"""
src/data/split.py
===================
Scene-wise dataset splitting into train/val/test sets.

Why "scene-wise" rather than "tile-wise" splitting
-----------------------------------------------------
A naive random split performed AFTER tiling would assign individual tiles
from the *same* parent scene to different splits. Because adjacent tiles
overlap (see `tiling.py`, default 32px overlap) and even non-overlapping
tiles from the same scene share strong spatial autocorrelation (similar
atmospheric conditions, similar regional land-cover statistics, identical
sensor calibration pass), tile-wise random splitting leaks information
between train and validation/test sets, producing optimistic and invalid
metrics.

We instead split at the SCENE level: entire Landsat scenes are assigned
wholesale to train, val, or test before tiling ever runs. This guarantees
zero spatial/temporal overlap between splits and yields evaluation metrics
that better reflect real generalization to unseen geography.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

from src.utils.logger import get_logger

logger = get_logger("visionir.data")


def list_scene_dirs(raw_data_dir: str) -> List[str]:
    """
    Enumerate scene directories under `raw_data_dir`. Each subdirectory is
    expected to be one Landsat scene containing its band GeoTIFFs.
    """
    root = Path(raw_data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")
    scene_dirs = [str(p) for p in sorted(root.iterdir()) if p.is_dir()]
    if not scene_dirs:
        logger.warning(f"No scene subdirectories found under {raw_data_dir}")
    return scene_dirs


def scene_wise_split(
    scene_dirs: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Randomly partition a list of scene directory paths into train/val/test
    sets at the scene level, using a fixed seed for reproducibility.

    Raises
    ------
    ValueError if the ratios do not sum to ~1.0.
    """
    total = train_ratio + val_ratio + test_ratio
    if not abs(total - 1.0) < 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    rng = random.Random(seed)
    shuffled = scene_dirs.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_scenes = shuffled[:n_train]
    val_scenes = shuffled[n_train : n_train + n_val]
    test_scenes = shuffled[n_train + n_val :]

    logger.info(
        f"[scene_wise_split] total={n} -> train={len(train_scenes)}, "
        f"val={len(val_scenes)}, test={len(test_scenes)}"
    )

    return {"train": train_scenes, "val": val_scenes, "test": test_scenes}


def save_split_manifest(split: Dict[str, List[str]], out_path: str) -> None:
    """Persist the scene split assignment to a YAML manifest for reproducibility
    and so downstream tiling/dataset-building scripts read a fixed record
    rather than re-randomizing on every run."""
    import yaml

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(split, f, sort_keys=False)
    logger.info(f"Saved split manifest to {out_path}")


def load_split_manifest(manifest_path: str) -> Dict[str, List[str]]:
    """Load a previously saved split manifest YAML."""
    import yaml

    with open(manifest_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
