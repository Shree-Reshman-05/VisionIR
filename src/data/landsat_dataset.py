"""
src/data/landsat_dataset.py
=============================
Custom PyTorch `Dataset` that ties together band extraction, preprocessing,
and augmentation into individual (IR, RGB[, mask]) training examples,
addressed by a pre-computed list of `TileRecord`s.

Two dataset variants are provided:

    * LandsatIRRGBDataset
        Returns (ir_tensor, rgb_tensor) pairs. Used for:
            - Real-ESRGAN enhancement/super-resolution training (IR only,
              RGB ignored / not loaded)
            - As the base building block for the colorization dataset below

    * LandsatColorizationDataset
        Returns (ir_tensor, rgb_tensor, semantic_mask_tensor) triples,
        consumed by the Pix2PixHD semantic-guided colorization module. The
        semantic mask is produced by a TRAINED SegFormer model at dataset-
        build time (see src/segmentation/inference.py) and cached to disk
        as single-channel PNG/NumPy label maps, rather than re-run on every
        __getitem__ call, for performance.

Both datasets read directly from disk per-tile via a `rasterio.windows.
Window`, which avoids ever materializing a full ~7000x8000 Landsat scene in
memory — GDAL/rasterio perform efficient windowed reads directly against
the GeoTIFF's internal tiling/overview structure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from rasterio.windows import Window
from torch.utils.data import Dataset

from src.data.augmentation import JointAugmentor
from src.data.band_extraction import LandsatBandExtractor
from src.data.preprocessing import PreprocessingPipeline
from src.data.tiling import TileRecord
from src.utils.logger import get_logger

logger = get_logger("visionir.data")


class LandsatIRRGBDataset(Dataset):
    """
    Base dataset yielding (IR, RGB) tile pairs.

    Parameters
    ----------
    tile_records : list of TileRecord describing which (scene, row_off,
                   col_off) windows belong to this split.
    dataset_cfg  : the full parsed `dataset_config.yaml` (ConfigDict or dict).
    split        : "train" | "val" | "test" — controls whether augmentation
                   is applied (only for "train").
    thermal_bands: which thermal band(s) to use as IR input, default ("B10",).
    """

    def __init__(
        self,
        tile_records: List[TileRecord],
        dataset_cfg: dict,
        split: str = "train",
        thermal_bands: Tuple[str, ...] = ("B10",),
    ):
        self.tile_records = tile_records
        self.dataset_cfg = dataset_cfg
        self.split = split
        self.thermal_bands = thermal_bands

        self.preprocessor = PreprocessingPipeline(dataset_cfg["preprocessing"])

        aug_cfg = dataset_cfg.get("augmentation", {})
        # Augmentation only applied on the training split.
        self.augmentor = JointAugmentor(
            aug_cfg if split == "train" else {**aug_cfg, "enabled": False},
            has_mask=False,
        )

        # Cache one LandsatBandExtractor per unique scene_dir to avoid
        # re-opening / re-parsing GeoTIFF headers on every __getitem__ call.
        self._extractor_cache: Dict[str, LandsatBandExtractor] = {}

    def __len__(self) -> int:
        return len(self.tile_records)

    def _get_extractor(self, scene_dir: str) -> LandsatBandExtractor:
        if scene_dir not in self._extractor_cache:
            self._extractor_cache[scene_dir] = LandsatBandExtractor(scene_dir)
        return self._extractor_cache[scene_dir]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.tile_records[idx]
        extractor = self._get_extractor(record.scene_dir)
        window = Window(
            record.col_off, record.row_off, record.tile_size, record.tile_size
        )

        # --- Read raw bands for this tile -------------------------------
        ir_raw = extractor.read_thermal_stack(bands=self.thermal_bands, window=window)
        rgb_raw = extractor.read_rgb_stack(window=window)

        ir_single = ir_raw[..., 0]  # primary thermal band (B10) as (H, W)

        try:
            qa_tile = extractor.read_qa_mask(window=window)
            from src.data.tiling import _qa_invalid_mask

            valid_mask = ~_qa_invalid_mask(qa_tile)
        except FileNotFoundError:
            valid_mask = None

        # --- Preprocess (normalize, denoise, contrast-enhance) ----------
        ir_proc = self.preprocessor.process_ir(ir_single, valid_mask=valid_mask)
        rgb_proc = self.preprocessor.process_rgb(rgb_raw, valid_mask=valid_mask)

        # --- Augment (train split only) ----------------------------------
        aug_out = self.augmentor(ir=ir_proc, rgb=rgb_proc)
        ir_aug, rgb_aug = aug_out["ir"], aug_out["rgb"]

        # --- To tensor: (H,W) -> (1,H,W) ; (H,W,3) -> (3,H,W) ------------
        ir_tensor = torch.from_numpy(ir_aug).float().unsqueeze(0)
        rgb_tensor = torch.from_numpy(rgb_aug).float().permute(2, 0, 1)

        return {
            "ir": ir_tensor,
            "rgb": rgb_tensor,
            "scene_id": record.scene_id,
            "row_off": record.row_off,
            "col_off": record.col_off,
        }


class LandsatColorizationDataset(LandsatIRRGBDataset):
    """
    Extends LandsatIRRGBDataset with a pre-computed semantic segmentation
    mask per tile, used as the additional conditioning input to the
    Pix2PixHD generator.

    `mask_dir` is expected to contain one .npy (or .png) label map per tile,
    named consistently with the tile identity
    (f"{scene_id}_{row_off}_{col_off}.npy"), produced ahead-of-time by
    running trained-SegFormer batch inference over the same tile index
    (see src/segmentation/inference.py::run_batch_inference).
    """

    def __init__(
        self,
        tile_records: List[TileRecord],
        dataset_cfg: dict,
        mask_dir: str,
        num_classes: int = 6,
        split: str = "train",
        thermal_bands: Tuple[str, ...] = ("B10",),
    ):
        super().__init__(
            tile_records, dataset_cfg, split=split, thermal_bands=thermal_bands
        )
        self.mask_dir = Path(mask_dir)
        self.num_classes = num_classes

        aug_cfg = dataset_cfg.get("augmentation", {})
        # Re-instantiate the augmentor with mask support enabled so the
        # geometric transforms apply identically to ir/rgb/mask together.
        self.augmentor = JointAugmentor(
            aug_cfg if split == "train" else {**aug_cfg, "enabled": False},
            has_mask=True,
        )

    def _mask_path(self, record: TileRecord) -> Path:
        fname = f"{record.scene_id}_{record.row_off}_{record.col_off}.npy"
        return self.mask_dir / fname

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.tile_records[idx]
        extractor = self._get_extractor(record.scene_dir)
        window = Window(
            record.col_off, record.row_off, record.tile_size, record.tile_size
        )

        ir_raw = extractor.read_thermal_stack(bands=self.thermal_bands, window=window)
        rgb_raw = extractor.read_rgb_stack(window=window)
        ir_single = ir_raw[..., 0]

        try:
            qa_tile = extractor.read_qa_mask(window=window)
            from src.data.tiling import _qa_invalid_mask

            valid_mask = ~_qa_invalid_mask(qa_tile)
        except FileNotFoundError:
            valid_mask = None

        ir_proc = self.preprocessor.process_ir(ir_single, valid_mask=valid_mask)
        rgb_proc = self.preprocessor.process_rgb(rgb_raw, valid_mask=valid_mask)

        mask_path = self._mask_path(record)
        if mask_path.exists():
            mask = np.load(mask_path).astype(np.int64)
        else:
            logger.warning(
                f"Mask not found for tile {mask_path}, defaulting to bare_land class."
            )
            mask = np.full(
                ir_proc.shape, fill_value=self.num_classes - 1, dtype=np.int64
            )

        aug_out = self.augmentor(ir=ir_proc, rgb=rgb_proc, mask=mask)
        ir_aug, rgb_aug, mask_aug = aug_out["ir"], aug_out["rgb"], aug_out["mask"]

        ir_tensor = torch.from_numpy(ir_aug).float().unsqueeze(0)
        rgb_tensor = torch.from_numpy(rgb_aug).float().permute(2, 0, 1)

        # One-hot encode the semantic mask -> (num_classes, H, W), which is
        # the conditioning format expected by the Pix2PixHD generator
        # (concatenated channel-wise with the IR tensor).
        mask_tensor = torch.from_numpy(mask_aug).long()
        mask_onehot = (
            torch.nn.functional.one_hot(
                mask_tensor.clamp(0, self.num_classes - 1), num_classes=self.num_classes
            )
            .permute(2, 0, 1)
            .float()
        )

        return {
            "ir": ir_tensor,
            "rgb": rgb_tensor,
            "mask": mask_tensor,
            "mask_onehot": mask_onehot,
            "scene_id": record.scene_id,
            "row_off": record.row_off,
            "col_off": record.col_off,
        }
