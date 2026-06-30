"""
src/data/dataloader.py
========================
High-level factory functions that assemble the full dataset pipeline
(scene listing -> scene-wise split -> tiling -> Dataset -> DataLoader) into
a few simple calls used by each module's train.py.
"""

from __future__ import annotations

from typing import Dict

from torch.utils.data import DataLoader

from src.data.landsat_dataset import LandsatColorizationDataset, LandsatIRRGBDataset
from src.data.split import (
    list_scene_dirs,
    load_split_manifest,
    save_split_manifest,
    scene_wise_split,
)
from src.data.tiling import TileGenerator
from src.utils.logger import get_logger

logger = get_logger("visionir.data")


def build_scene_splits(
    dataset_cfg: dict, raw_data_dir: str, manifest_path: str
) -> Dict[str, list]:
    """
    Build (or load, if it already exists) the scene-wise train/val/test
    split manifest. Reusing an existing manifest across the ESRGAN,
    SegFormer, and Pix2PixHD training runs guarantees all three modules
    are trained/evaluated on IDENTICAL scene partitions, which is required
    for the downstream evaluation in Part 2 to be a fair apples-to-apples
    comparison across the full pipeline.
    """
    import os

    if os.path.exists(manifest_path):
        logger.info(f"Loading existing split manifest from {manifest_path}")
        return load_split_manifest(manifest_path)

    scene_dirs = list_scene_dirs(raw_data_dir)
    split_cfg = dataset_cfg["split"]
    splits = scene_wise_split(
        scene_dirs,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=split_cfg.get("random_seed", 42),
    )
    save_split_manifest(splits, manifest_path)
    return splits


def build_tile_records(
    dataset_cfg: dict, scene_dirs_by_split: Dict[str, list]
) -> Dict[str, list]:
    """Run the TileGenerator over each split's scene directories."""
    tiling_cfg = dataset_cfg["tiling"]
    generator = TileGenerator(
        tile_size=tiling_cfg["tile_size"],
        overlap=tiling_cfg["overlap"],
        min_valid_pixel_ratio=tiling_cfg["min_valid_pixel_ratio"],
    )

    tile_records_by_split = {}
    for split_name, scene_dirs in scene_dirs_by_split.items():
        records = generator.generate_for_scene_list(scene_dirs)
        tile_records_by_split[split_name] = records
        logger.info(f"[{split_name}] total tiles: {len(records)}")
    return tile_records_by_split


def build_enhancement_dataloaders(
    dataset_cfg: dict,
    raw_data_dir: str = "data/raw",
    manifest_path: str = "data/processed/split_manifest.yaml",
) -> Dict[str, DataLoader]:
    """
    Build train/val/test DataLoaders yielding (IR, RGB) pairs — used by the
    Real-ESRGAN enhancement module (RGB is loaded alongside IR here purely
    for optional auxiliary supervision/visualization; ESRGAN's primary loss
    operates on the IR channel itself per esrgan_config.yaml).
    """
    scene_splits = build_scene_splits(dataset_cfg, raw_data_dir, manifest_path)
    tile_splits = build_tile_records(dataset_cfg, scene_splits)

    dl_cfg = dataset_cfg["dataloader"]
    loaders = {}
    for split_name, records in tile_splits.items():
        dataset = LandsatIRRGBDataset(records, dataset_cfg, split=split_name)
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=dl_cfg["batch_size"],
            shuffle=(dl_cfg["shuffle_train"] if split_name == "train" else False),
            num_workers=dl_cfg["num_workers"],
            pin_memory=dl_cfg["pin_memory"],
            drop_last=(dl_cfg["drop_last"] if split_name == "train" else False),
            persistent_workers=dl_cfg.get("persistent_workers", True)
            and dl_cfg["num_workers"] > 0,
            prefetch_factor=(
                dl_cfg.get("prefetch_factor", 2) if dl_cfg["num_workers"] > 0 else None
            ),
        )
    return loaders


def build_colorization_dataloaders(
    dataset_cfg: dict,
    mask_dir: str,
    num_classes: int = 6,
    raw_data_dir: str = "data/raw",
    manifest_path: str = "data/processed/split_manifest.yaml",
) -> Dict[str, DataLoader]:
    """
    Build train/val/test DataLoaders yielding (IR, RGB, semantic mask)
    triples for the Pix2PixHD semantic-guided colorization module. Requires
    `mask_dir` to already contain SegFormer-inferred label maps for every
    tile (produced by src/segmentation/inference.py ahead of colorization
    training).
    """
    scene_splits = build_scene_splits(dataset_cfg, raw_data_dir, manifest_path)
    tile_splits = build_tile_records(dataset_cfg, scene_splits)

    dl_cfg = dataset_cfg["dataloader"]
    loaders = {}
    for split_name, records in tile_splits.items():
        dataset = LandsatColorizationDataset(
            records,
            dataset_cfg,
            mask_dir=mask_dir,
            num_classes=num_classes,
            split=split_name,
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=dl_cfg["batch_size"],
            shuffle=(dl_cfg["shuffle_train"] if split_name == "train" else False),
            num_workers=dl_cfg["num_workers"],
            pin_memory=dl_cfg["pin_memory"],
            drop_last=(dl_cfg["drop_last"] if split_name == "train" else False),
            persistent_workers=dl_cfg.get("persistent_workers", True)
            and dl_cfg["num_workers"] > 0,
            prefetch_factor=(
                dl_cfg.get("prefetch_factor", 2) if dl_cfg["num_workers"] > 0 else None
            ),
        )
    return loaders
