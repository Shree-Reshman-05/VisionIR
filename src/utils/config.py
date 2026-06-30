"""
src/utils/config.py
====================
Configuration loading utility.

Design rationale
-----------------
Every module in VisionIR (dataset pipeline, Real-ESRGAN, SegFormer, Pix2PixHD)
is driven entirely by YAML configuration files rather than hard-coded
constants. This is standard practice in research-grade pipelines because it:

    1. Makes every experiment reproducible and diffable (the YAML *is* the
       experiment record).
    2. Decouples code from hyperparameters, so the same training script can
       run dozens of ablations by only swapping a config file.
    3. Allows the `base_config.yaml` to hold project-wide settings (seed,
       device, paths) that are merged into every module-specific config,
       avoiding duplication.

We implement a tiny dot-accessible dictionary wrapper (`ConfigDict`) instead
of pulling in a heavier framework (e.g. full Hydra object composition) to
keep Part 1 lightweight and dependency-minimal, while still supporting
nested attribute access such as `cfg.training.learning_rate`.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigDict(dict):
    """
    A dictionary that also supports attribute-style access, recursively.

    Example
    -------
    >>> cfg = ConfigDict({"training": {"epochs": 100}})
    >>> cfg.training.epochs
    100
    """

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(f"No such config key: '{key}'") from exc
        if isinstance(value, dict) and not isinstance(value, ConfigDict):
            value = ConfigDict(value)
            self[key] = value
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError as exc:
            raise AttributeError(f"No such config key: '{key}'") from exc


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge `override` into `base`, returning a new dict.
    Keys present in `override` take precedence; nested dicts are merged
    rather than replaced wholesale.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a single YAML file into a plain dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_config(
    module_config_path: str | Path,
    base_config_path: str | Path = "configs/base_config.yaml",
) -> ConfigDict:
    """
    Load a module-specific config (e.g. esrgan_config.yaml) and deep-merge it
    on top of the shared base_config.yaml, returning a dot-accessible
    ConfigDict.

    Parameters
    ----------
    module_config_path : path to the module YAML (esrgan/segformer/pix2pixhd/dataset)
    base_config_path    : path to the project-wide base config

    Returns
    -------
    ConfigDict combining base + module settings, module settings win on conflict.
    """
    base_cfg = load_yaml(base_config_path) if os.path.exists(base_config_path) else {}
    module_cfg = load_yaml(module_config_path)
    merged = _deep_merge(base_cfg, module_cfg)
    return ConfigDict(merged)


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Persist a config dict to YAML (used to snapshot the exact config used
    for a given training run, alongside its checkpoints, for reproducibility)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False, default_flow_style=False)
