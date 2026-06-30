"""
src/data/band_extraction.py
============================
Band-level reading and extraction from Landsat 8/9 Collection-2 Level-1
GeoTIFF products using `rasterio` (which wraps GDAL).

Background — why these specific bands
--------------------------------------
Landsat 8/9 carries two instruments:

    * OLI  (Operational Land Imager)        — 9 reflective bands, 30m (15m pan)
    * TIRS (Thermal Infrared Sensor)        — 2 thermal bands, 100m (resampled to 30m)

For this project:

    * Band 10 (10.60-11.19 um) is the PRIMARY thermal infrared band. It has
      lower calibration uncertainty than Band 11 due to reduced
      out-of-band stray light contamination, making it the preferred single
      -band input for IR colorization research (USGS guidance recommends
      Band 10 over Band 11 for single-band LST/thermal applications).
    * Band 11 (11.50-12.51 um) is retained as an auxiliary/optional channel
      — useful for split-window techniques or as an auxiliary input channel
      during ablation, but is NOT used as the primary network input here.
    * Bands 4, 3, 2 (Red, Green, Blue, each 0.45-0.67 um, 30m) form the
      RGB ground-truth supervision target the colorization network is
      trained to reconstruct from the IR input.

Each Landsat product is delivered as one GeoTIFF per band
(e.g. LC08_..._B10.TIF, LC08_..._B4.TIF, ...), all co-registered to the
same UTM grid, which is what allows simple pixel-wise stacking without
re-projection in the common case where all bands share the same CRS/transform.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window

from src.utils.logger import get_logger

logger = get_logger("visionir.data")


@dataclass
class BandMeta:
    """Lightweight container for a single band's raster metadata."""

    path: str
    crs: str
    transform: rasterio.Affine
    width: int
    height: int
    dtype: str
    nodata: Optional[float]


class LandsatBandExtractor:
    """
    Reads individual Landsat band GeoTIFFs for a given scene directory and
    assembles them into aligned NumPy arrays for downstream processing.

    A Landsat scene directory is expected to follow USGS naming convention:
        LC08_L1TP_<path><row>_<date>_<proc_date>_02_T1_B<N>.TIF

    Usage
    -----
    >>> extractor = LandsatBandExtractor(scene_dir="data/raw/LC08_..._T1")
    >>> thermal = extractor.read_band("B10")           # (H, W) float32
    >>> rgb     = extractor.read_rgb_stack()            # (H, W, 3) float32
    """

    # Maps human-readable band keys to the USGS filename band suffix.
    BAND_SUFFIX_MAP = {
        "B2": "B2",  # Blue
        "B3": "B3",  # Green
        "B4": "B4",  # Red
        "B10": "B10",  # TIRS thermal 1 (primary)
        "B11": "B11",  # TIRS thermal 2 (auxiliary)
        "QA_PIXEL": "QA_PIXEL",  # cloud / quality bitmask
    }

    def __init__(self, scene_dir: str):
        self.scene_dir = Path(scene_dir)
        if not self.scene_dir.exists():
            raise FileNotFoundError(f"Scene directory does not exist: {scene_dir}")
        self.scene_id = self._infer_scene_id()
        self._band_meta_cache: Dict[str, BandMeta] = {}

    # ------------------------------------------------------------------ #
    def _infer_scene_id(self) -> str:
        """Infer the USGS scene ID prefix from any *_B*.TIF file present."""
        tifs = sorted(self.scene_dir.glob("*_B*.TIF")) + sorted(
            self.scene_dir.glob("*_B*.tif")
        )
        if not tifs:
            raise FileNotFoundError(
                f"No Landsat band GeoTIFFs found in {self.scene_dir}"
            )
        fname = tifs[0].stem
        # Strip the trailing "_B<N>" component to recover the common scene prefix.
        scene_id = fname.rsplit("_B", 1)[0]
        return scene_id

    def _band_path(self, band_key: str) -> Path:
        suffix = self.BAND_SUFFIX_MAP[band_key]
        candidates = [
            self.scene_dir / f"{self.scene_id}_{suffix}.TIF",
            self.scene_dir / f"{self.scene_id}_{suffix}.tif",
        ]
        for c in candidates:
            if c.exists():
                return c
        raise FileNotFoundError(
            f"Band file for '{band_key}' not found under {self.scene_dir} "
            f"(expected one of {candidates})"
        )

    # ------------------------------------------------------------------ #
    def read_band(self, band_key: str, window: Optional[Window] = None) -> np.ndarray:
        """
        Read a single band as a float32 NumPy array of shape (H, W).

        Parameters
        ----------
        band_key : one of "B2","B3","B4","B10","B11","QA_PIXEL"
        window   : optional rasterio.windows.Window to read a sub-region
                   (used internally by the tiling module to avoid loading
                   full scenes into memory).
        """
        path = self._band_path(band_key)
        with rasterio.open(path) as src:
            if band_key not in self._band_meta_cache:
                self._band_meta_cache[band_key] = BandMeta(
                    path=str(path),
                    crs=str(src.crs),
                    transform=src.transform,
                    width=src.width,
                    height=src.height,
                    dtype=str(src.dtypes[0]),
                    nodata=src.nodata,
                )
            arr = src.read(1, window=window).astype(np.float32)
        logger.debug(f"Read band {band_key} from {path} shape={arr.shape}")
        return arr

    def get_meta(self, band_key: str) -> BandMeta:
        if band_key not in self._band_meta_cache:
            self.read_band(band_key, window=Window(0, 0, 1, 1))
        return self._band_meta_cache[band_key]

    # ------------------------------------------------------------------ #
    def read_thermal_stack(
        self, bands: Tuple[str, ...] = ("B10",), window: Optional[Window] = None
    ) -> np.ndarray:
        """
        Read and stack the requested thermal band(s) into shape (H, W, C).
        Default is Band 10 only (the primary IR channel used as network input).
        """
        arrays = [self.read_band(b, window=window) for b in bands]
        self._assert_same_shape(arrays)
        return np.stack(arrays, axis=-1)

    def read_rgb_stack(self, window: Optional[Window] = None) -> np.ndarray:
        """
        Read and stack Red(B4), Green(B3), Blue(B2) bands into shape (H, W, 3),
        in conventional RGB channel order. This stack is the supervision
        target for the colorization network.
        """
        r = self.read_band("B4", window=window)
        g = self.read_band("B3", window=window)
        b = self.read_band("B2", window=window)
        self._assert_same_shape([r, g, b])
        return np.stack([r, g, b], axis=-1)

    def read_qa_mask(self, window: Optional[Window] = None) -> np.ndarray:
        """
        Read the QA_PIXEL band, used by the tiling module to discard tiles
        dominated by cloud / cloud-shadow / fill pixels.
        """
        return self.read_band("QA_PIXEL", window=window).astype(np.uint16)

    @staticmethod
    def _assert_same_shape(arrays: List[np.ndarray]) -> None:
        shapes = {a.shape for a in arrays}
        if len(shapes) > 1:
            raise ValueError(
                f"Band arrays are not co-registered (mismatched shapes: {shapes}). "
                f"Consider reprojecting with `reproject_to_reference` first."
            )


def reproject_to_reference(
    src_path: str,
    reference_path: str,
    dst_path: str,
    resampling: Resampling = Resampling.bilinear,
) -> str:
    """
    Reproject/resample `src_path` onto the exact CRS/transform/grid of
    `reference_path`. Needed in the rare case where thermal (100m native,
    resampled to 30m by USGS) and reflective bands are NOT already
    perfectly co-registered for a given product generation, or when mixing
    scenes from adjacent path/rows.

    This is a thin, well-documented wrapper around rasterio's reproject(),
    used as a pre-processing safety net before band stacking.
    """
    with rasterio.open(reference_path) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width, ref_height = ref.width, ref.height

    with rasterio.open(src_path) as src:
        kwargs = src.meta.copy()
        kwargs.update(
            {
                "crs": ref_crs,
                "transform": ref_transform,
                "width": ref_width,
                "height": ref_height,
            }
        )
        with rasterio.open(dst_path, "w", **kwargs) as dst:
            for band_idx in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_idx),
                    destination=rasterio.band(dst, band_idx),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=resampling,
                )
    logger.info(
        f"Reprojected {src_path} -> {dst_path} onto reference grid of {reference_path}"
    )
    return dst_path
