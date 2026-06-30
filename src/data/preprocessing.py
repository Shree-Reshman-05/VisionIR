"""
src/data/preprocessing.py
==========================
Radiometric preprocessing for IR and RGB band arrays prior to tiling /
network ingestion: normalization, contrast enhancement (CLAHE / histogram
equalization), and noise removal.

Mathematical background
------------------------

1. Min-Max Normalization
   Maps raw band values x (after applying scale_factor / add_offset to get
   physical units) into [0, 1]:

        x_norm = (x - x_min) / (x_max - x_min + eps)

   x_min/x_max are computed per-scene (robust to inter-scene radiometric
   variation caused by atmospheric/seasonal differences) rather than as a
   single global constant.

2. Percentile-Clip Normalization
   Raw satellite bands often contain extreme outliers (sensor noise,
   un-masked cloud edges, sun-glint) that compress the dynamic range of the
   majority of valid pixels under naive min-max scaling. We instead clip to
   the [p_low, p_high] percentile range (default [2, 98]) before min-max
   scaling:

        x_clip = clip(x, percentile(x, p_low), percentile(x, p_high))
        x_norm = (x_clip - low) / (high - low + eps)

   This is the recommended default for thermal bands in this project.

3. Z-Score Standardization
        x_std = (x - mean(x)) / (std(x) + eps)
   Used optionally when a network architecture expects zero-mean / unit
   variance input rather than a bounded [0,1] range.

4. CLAHE (Contrast Limited Adaptive Histogram Equalization)
   Standard histogram equalization computes a single global cumulative
   distribution function (CDF) for the whole image and remaps intensities
   via that CDF. This over-amplifies noise in regions that are already
   nearly uniform (e.g. large water bodies) and can saturate other regions.
   CLAHE divides the image into small contextual tiles (`tile_grid_size`),
   equalizes each tile's local histogram independently, but *clips* each
   histogram bin at `clip_limit` before computing the CDF, redistributing
   the clipped excess uniformly across bins. This bounds the local
   contrast amplification and avoids the classic "halo" / noise-boosting
   artifact of plain adaptive histogram equalization. CLAHE is applied to
   the normalized IR band to recover local thermal contrast that is
   otherwise compressed (e.g. inside agricultural or forested low-variance
   regions) before it reaches the super-resolution network.

5. Non-Local Means Denoising
   For a pixel p, classic local filters (Gaussian, median) average only a
   small spatial neighborhood, blurring fine structures. Non-local means
   instead computes a weighted average over *all* pixels q in a search
   window, where the weight w(p,q) is based on the similarity of small
   patches centered at p and q:

        NLM(p) = (1/Z) * sum_q  w(p,q) * I(q)
        w(p,q) = exp( -||Patch(p) - Patch(q)||^2 / h^2 )

   This preserves edges and texture far better than Gaussian blur because
   weights are driven by patch similarity rather than purely spatial
   distance, which matters for thermal imagery where boundaries between
   land-cover classes (e.g. water/land) carry the semantic signal that the
   downstream segmentation and colorization stages depend on.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger("visionir.data")

EPS = 1e-8


class Normalizer:
    """Implements min-max, percentile-clip, and z-score normalization."""

    def __init__(
        self,
        method: str = "percentile_clip",
        percentile_clip: Tuple[float, float] = (2, 98),
        target_range: Tuple[float, float] = (0.0, 1.0),
    ):
        assert method in ("min_max", "percentile_clip", "z_score")
        self.method = method
        self.p_low, self.p_high = percentile_clip
        self.lo, self.hi = target_range

    def __call__(
        self, x: np.ndarray, valid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Normalize a single-band or multi-band array of shape (H, W) or
        (H, W, C). Normalization statistics are computed per-channel.

        `valid_mask` (bool array, True = valid pixel) restricts statistic
        computation to valid (non-nodata, non-cloud) pixels when provided,
        preventing nodata fill values (commonly 0) from skewing min/max.
        """
        x = x.astype(np.float32)
        single_channel = x.ndim == 2
        if single_channel:
            x = x[..., None]

        out = np.empty_like(x, dtype=np.float32)
        for c in range(x.shape[-1]):
            channel = x[..., c]
            mask = (
                valid_mask
                if valid_mask is not None
                else np.ones_like(channel, dtype=bool)
            )
            valid_vals = channel[mask]
            if valid_vals.size == 0:
                out[..., c] = 0.0
                continue

            if self.method == "min_max":
                lo, hi = valid_vals.min(), valid_vals.max()
                channel_clipped = channel
            elif self.method == "percentile_clip":
                lo = np.percentile(valid_vals, self.p_low)
                hi = np.percentile(valid_vals, self.p_high)
                channel_clipped = np.clip(channel, lo, hi)
            else:  # z_score
                mean, std = valid_vals.mean(), valid_vals.std()
                out[..., c] = (channel - mean) / (std + EPS)
                continue

            scaled = (channel_clipped - lo) / (hi - lo + EPS)
            out[..., c] = scaled * (self.hi - self.lo) + self.lo

        return out[..., 0] if single_channel else out


class CLAHEEnhancer:
    """Contrast Limited Adaptive Histogram Equalization wrapper (OpenCV)."""

    def __init__(
        self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)
    ):
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size)
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE to a single-channel float image in [0, 1]. Internally
        rescales to uint8 (OpenCV CLAHE requires 8-bit or 16-bit single
        channel input), applies CLAHE, then rescales back to [0, 1] float32.
        """
        assert x.ndim == 2, "CLAHEEnhancer expects a single-channel (H, W) array"
        x_uint8 = np.clip(x * 255.0, 0, 255).astype(np.uint8)
        enhanced = self.clahe.apply(x_uint8)
        return enhanced.astype(np.float32) / 255.0


class HistogramEqualizer:
    """Global histogram equalization (alternative to CLAHE)."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        assert x.ndim == 2
        x_uint8 = np.clip(x * 255.0, 0, 255).astype(np.uint8)
        equalized = cv2.equalizeHist(x_uint8)
        return equalized.astype(np.float32) / 255.0


class Denoiser:
    """
    Noise removal for IR imagery. Supports non-local means (default,
    edge-preserving), Gaussian, median, and bilateral filtering.
    """

    def __init__(
        self,
        method: str = "non_local_means",
        h: float = 7.0,
        template_window_size: int = 7,
        search_window_size: int = 21,
    ):
        assert method in ("non_local_means", "gaussian", "median", "bilateral")
        self.method = method
        self.h = h
        self.template_window_size = template_window_size
        self.search_window_size = search_window_size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        assert x.ndim == 2, "Denoiser expects a single-channel (H, W) array"
        x_uint8 = np.clip(x * 255.0, 0, 255).astype(np.uint8)

        if self.method == "non_local_means":
            denoised = cv2.fastNlMeansDenoising(
                x_uint8,
                h=self.h,
                templateWindowSize=self.template_window_size,
                searchWindowSize=self.search_window_size,
            )
        elif self.method == "gaussian":
            denoised = cv2.GaussianBlur(x_uint8, (5, 5), 0)
        elif self.method == "median":
            denoised = cv2.medianBlur(x_uint8, 5)
        else:  # bilateral
            denoised = cv2.bilateralFilter(x_uint8, d=9, sigmaColor=75, sigmaSpace=75)

        return denoised.astype(np.float32) / 255.0


class PreprocessingPipeline:
    """
    Convenience orchestrator that chains Normalizer -> Denoiser -> CLAHE /
    HistogramEqualizer according to a parsed `dataset_config.yaml`
    `preprocessing` section. Used by LandsatDataset.__getitem__.
    """

    def __init__(self, preprocessing_cfg: dict):
        norm_cfg = preprocessing_cfg["normalization"]
        self.normalizer = Normalizer(
            method=norm_cfg["method"],
            percentile_clip=tuple(norm_cfg.get("percentile_clip", (2, 98))),
            target_range=tuple(norm_cfg.get("target_range", (0.0, 1.0))),
        )

        self.clahe = None
        if preprocessing_cfg.get("clahe", {}).get("enabled", False):
            clahe_cfg = preprocessing_cfg["clahe"]
            self.clahe = CLAHEEnhancer(
                clip_limit=clahe_cfg.get("clip_limit", 2.0),
                tile_grid_size=tuple(clahe_cfg.get("tile_grid_size", (8, 8))),
            )

        self.hist_eq = None
        if preprocessing_cfg.get("histogram_equalization", {}).get("enabled", False):
            self.hist_eq = HistogramEqualizer()

        self.denoiser = None
        if preprocessing_cfg.get("denoising"):
            d_cfg = preprocessing_cfg["denoising"]
            self.denoiser = Denoiser(
                method=d_cfg.get("method", "non_local_means"),
                h=d_cfg.get("h", 7.0),
                template_window_size=d_cfg.get("template_window_size", 7),
                search_window_size=d_cfg.get("search_window_size", 21),
            )

    def process_ir(
        self, ir: np.ndarray, valid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Full IR preprocessing chain: normalize -> denoise -> contrast enhance."""
        out = self.normalizer(ir, valid_mask=valid_mask)
        if self.denoiser is not None:
            out = self.denoiser(out)
        if self.clahe is not None:
            out = self.clahe(out)
        elif self.hist_eq is not None:
            out = self.hist_eq(out)
        return out

    def process_rgb(
        self, rgb: np.ndarray, valid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """RGB ground-truth preprocessing: normalization only (no denoising/
        contrast enhancement — we want the network to learn to predict the
        authentic radiometric RGB signal, not an artificially enhanced one)."""
        return self.normalizer(rgb, valid_mask=valid_mask)
