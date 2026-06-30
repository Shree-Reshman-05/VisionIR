"""
src/data/augmentation.py
=========================
Data augmentation built on `albumentations`, applied jointly to the IR
input and the RGB target (and, where present, the semantic mask) so that
all three stay spatially aligned after geometric transforms.

Why these specific augmentations
----------------------------------
Satellite imagery has properties that differ from natural photographs and
constrain which augmentations are physically valid:

    * Rotations by 90/180/270 degrees and flips are always valid — there is
      no "canonical up" in a satellite scene, so these are free label-
      preserving augmentations (`rotate90_p`, `horizontal_flip_p`,
      `vertical_flip_p`).
    * Small-angle arbitrary rotation (`random_rotate`, limited to ~15
      degrees) is allowed but kept small to minimize the synthetic
      interpolation artifacts introduced near tile borders.
    * Brightness/contrast jitter simulates natural sensor radiometric
      variability between acquisitions (different sun angles, atmospheric
      conditions) without being so strong that it changes the semantic
      class of a pixel.
    * Mild Gaussian noise injection (`gauss_noise`) acts as a regularizer
      and also approximates additional sensor noise beyond what is already
      present, improving robustness of the enhancement network.
    * Coarse dropout (random rectangular occlusion) simulates small cloud
      fragments / sensor dropouts not fully caught by the QA mask filter,
      forcing the network to use contextual/semantic cues rather than
      purely local pixel values — directly supporting the "prevent
      hallucinated objects" project objective by training the network to
      be robust to missing local evidence.

We explicitly AVOID elastic transforms and aggressive color-jitter style
augmentations by default, since they can distort the geometric/radiometric
fidelity required for legitimate remote-sensing interpretation.
"""

from __future__ import annotations

from typing import Dict, Optional

import albumentations as A
import numpy as np


class JointAugmentor:
    """
    Wraps an albumentations.Compose pipeline configured to apply the SAME
    geometric transform to the IR image, the RGB target, and (optionally)
    the semantic segmentation mask simultaneously, using albumentations'
    `additional_targets` mechanism.
    """

    def __init__(self, aug_cfg: dict, has_mask: bool = False):
        self.enabled = aug_cfg.get("enabled", True)
        self.has_mask = has_mask

        transforms = []

        if aug_cfg.get("horizontal_flip_p", 0) > 0:
            transforms.append(A.HorizontalFlip(p=aug_cfg["horizontal_flip_p"]))
        if aug_cfg.get("vertical_flip_p", 0) > 0:
            transforms.append(A.VerticalFlip(p=aug_cfg["vertical_flip_p"]))
        if aug_cfg.get("rotate90_p", 0) > 0:
            transforms.append(A.RandomRotate90(p=aug_cfg["rotate90_p"]))

        rr = aug_cfg.get("random_rotate", {})
        if rr.get("enabled", False):
            transforms.append(
                A.Rotate(
                    limit=rr.get("limit_degrees", 15),
                    border_mode=0,  # constant border (avoids wrap-around artifacts)
                    p=rr.get("p", 0.3),
                )
            )

        bc = aug_cfg.get("brightness_contrast", {})
        if bc.get("enabled", False):
            transforms.append(
                A.RandomBrightnessContrast(
                    brightness_limit=bc.get("brightness_limit", 0.1),
                    contrast_limit=bc.get("contrast_limit", 0.1),
                    p=bc.get("p", 0.3),
                )
            )

        gn = aug_cfg.get("gauss_noise", {})
        if gn.get("enabled", False):
            transforms.append(
                A.GaussNoise(
                    var_limit=tuple(gn.get("var_limit", (5.0, 20.0))),
                    p=gn.get("p", 0.2),
                )
            )

        et = aug_cfg.get("elastic_transform", {})
        if et.get("enabled", False):
            transforms.append(A.ElasticTransform(p=et.get("p", 0.1)))

        cd = aug_cfg.get("coarse_dropout", {})
        if cd.get("enabled", False):
            transforms.append(
                A.CoarseDropout(
                    max_holes=cd.get("max_holes", 4),
                    max_height=cd.get("max_height", 16),
                    max_width=cd.get("max_width", 16),
                    fill_value=0,
                    p=cd.get("p", 0.2),
                )
            )

        additional_targets = {"rgb": "image"}
        if has_mask:
            additional_targets["mask"] = "mask"

        self.transform = A.Compose(transforms, additional_targets=additional_targets)

    def __call__(
        self,
        ir: np.ndarray,
        rgb: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Apply the joint augmentation pipeline.

        Parameters
        ----------
        ir   : (H, W) or (H, W, 1) float32 IR image in [0, 1]
        rgb  : (H, W, 3) float32 RGB image in [0, 1]
        mask : optional (H, W) int semantic class-index mask

        Returns
        -------
        dict with keys "ir", "rgb", and optionally "mask", all augmented
        consistently.
        """
        if not self.enabled:
            out = {"ir": ir, "rgb": rgb}
            if mask is not None:
                out["mask"] = mask
            return out

        kwargs = {"image": ir, "rgb": rgb}
        if mask is not None and self.has_mask:
            kwargs["mask"] = mask

        result = self.transform(**kwargs)

        out = {"ir": result["image"], "rgb": result["rgb"]}
        if mask is not None and self.has_mask:
            out["mask"] = result["mask"]
        return out
