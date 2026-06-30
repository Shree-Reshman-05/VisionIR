"""
src/data/tiling.py
====================
Tile (patch) generation from full Landsat scenes.

Why tiling is necessary
-------------------------
A single Landsat scene is roughly 7,000 x 8,000 pixels at 30m resolution
(~185km x 180km ground footprint) — far too large to fit through a CNN/GAN
in one forward pass at training time given realistic GPU memory budgets.
We therefore slide a fixed-size window (`tile_size`, default 256x256)
across each scene with a configurable `overlap`, producing many smaller,
co-registered (IR, RGB, QA-mask) patch triples that become individual
training examples.

Overlap and stride
--------------------
    stride = tile_size - overlap

A non-zero overlap (default 32px) serves two purposes:
    1. It increases the effective number of unique training samples
       extracted from limited scene coverage (important given satellite
       data scarcity relative to natural-image datasets).
    2. It is later used at *inference* time so that adjacent reconstructed
       tiles can be feather-blended across the overlapping border region,
       avoiding visible seams/grid artifacts in the reassembled full-scene
       output (see colorization inference module, Part 1 §7 and full-scene
       mosaicking, addressed further in Part 2).

Cloud / nodata filtering
--------------------------
Each candidate tile is evaluated against the Landsat QA_PIXEL bitmask
(bits flag fill, dilated cloud, cirrus, cloud, cloud shadow, snow). A tile
is DISCARDED if the fraction of flagged/invalid pixels exceeds
`1 - min_valid_pixel_ratio`. This prevents the network from training on
heavily-occluded patches where the IR signal does not correspond to any
real observable RGB ground cover (directly supporting the "prevent
hallucinated objects" objective — the network should never be asked to
invent RGB color for a surface it never actually observed due to cloud
occlusion).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np
from rasterio.windows import Window

from src.data.band_extraction import LandsatBandExtractor
from src.utils.logger import get_logger

logger = get_logger("visionir.data")

# Landsat Collection-2 QA_PIXEL bit flags (per USGS Landsat 8-9 QA band spec)
QA_BIT_FILL = 0
QA_BIT_DILATED_CLOUD = 1
QA_BIT_CIRRUS = 2
QA_BIT_CLOUD = 3
QA_BIT_CLOUD_SHADOW = 4
QA_BIT_SNOW = 5


@dataclass
class TileRecord:
    """Metadata describing one extracted tile, used to build the dataset index."""

    scene_id: str
    scene_dir: str
    row_off: int
    col_off: int
    tile_size: int
    valid_pixel_ratio: float


def _qa_invalid_mask(qa: np.ndarray) -> np.ndarray:
    """
    Build a boolean invalid-pixel mask from the QA_PIXEL bitmask: True where
    the pixel is fill, cloud, dilated cloud, cirrus, or cloud shadow.
    Snow is NOT excluded by default (snow-covered terrain is still a valid,
    if class-imbalanced, training example for bare_land/water boundary
    cases), but can be added trivially if desired.
    """
    qa = qa.astype(np.uint16)
    invalid = (
        ((qa >> QA_BIT_FILL) & 1).astype(bool)
        | ((qa >> QA_BIT_DILATED_CLOUD) & 1).astype(bool)
        | ((qa >> QA_BIT_CIRRUS) & 1).astype(bool)
        | ((qa >> QA_BIT_CLOUD) & 1).astype(bool)
        | ((qa >> QA_BIT_CLOUD_SHADOW) & 1).astype(bool)
    )
    return invalid


class TileGenerator:
    """
    Generates a list of `TileRecord`s for a given scene directory by sliding
    a (tile_size x tile_size) window with the configured stride, filtering
    out tiles that fail the cloud/nodata validity threshold.
    """

    def __init__(
        self,
        tile_size: int = 256,
        overlap: int = 32,
        min_valid_pixel_ratio: float = 0.85,
    ):
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap
        self.min_valid_pixel_ratio = min_valid_pixel_ratio

    def generate_for_scene(self, scene_dir: str) -> List[TileRecord]:
        """
        Slide the window across the full scene extent (using Band 10's
        raster dimensions as the reference grid) and return all tiles that
        pass the validity filter.
        """
        extractor = LandsatBandExtractor(scene_dir)
        meta = extractor.get_meta("B10")
        height, width = meta.height, meta.width

        records: List[TileRecord] = []
        n_total = 0
        n_kept = 0

        for row_off in range(0, height - self.tile_size + 1, self.stride):
            for col_off in range(0, width - self.tile_size + 1, self.stride):
                n_total += 1
                window = Window(col_off, row_off, self.tile_size, self.tile_size)

                try:
                    qa_tile = extractor.read_qa_mask(window=window)
                except FileNotFoundError:
                    # QA band absent — fall back to assuming full validity.
                    qa_tile = None

                if qa_tile is not None:
                    invalid_mask = _qa_invalid_mask(qa_tile)
                    valid_ratio = 1.0 - float(invalid_mask.mean())
                else:
                    valid_ratio = 1.0

                if valid_ratio >= self.min_valid_pixel_ratio:
                    records.append(
                        TileRecord(
                            scene_id=extractor.scene_id,
                            scene_dir=str(scene_dir),
                            row_off=row_off,
                            col_off=col_off,
                            tile_size=self.tile_size,
                            valid_pixel_ratio=valid_ratio,
                        )
                    )
                    n_kept += 1

        logger.info(
            f"[TileGenerator] scene={extractor.scene_id}: "
            f"{n_kept}/{n_total} tiles kept (valid_ratio >= {self.min_valid_pixel_ratio})"
        )
        return records

    def generate_for_scene_list(self, scene_dirs: List[str]) -> List[TileRecord]:
        """Generate tile records across multiple scenes, concatenating results."""
        all_records: List[TileRecord] = []
        for scene_dir in scene_dirs:
            try:
                all_records.extend(self.generate_for_scene(scene_dir))
            except FileNotFoundError as e:
                logger.warning(f"Skipping scene {scene_dir}: {e}")
        return all_records


def sliding_window_inference_grid(
    height: int, width: int, tile_size: int, overlap: int
) -> Iterator[Tuple[int, int]]:
    """
    Generator yielding (row_off, col_off) pairs covering the FULL extent of
    a (height, width) raster, including a final partial-step row/column
    clamp so the union of all windows fully covers the scene (used at
    inference time for full-scene reconstruction, unlike training tiling
    which drops the remainder).
    """
    stride = tile_size - overlap
    rows = list(range(0, max(height - tile_size, 0) + 1, stride))
    cols = list(range(0, max(width - tile_size, 0) + 1, stride))
    if rows[-1] != height - tile_size:
        rows.append(max(height - tile_size, 0))
    if cols[-1] != width - tile_size:
        cols.append(max(width - tile_size, 0))

    for r in rows:
        for c in cols:
            yield r, c
