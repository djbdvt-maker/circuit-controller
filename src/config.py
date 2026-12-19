"""YAML configuration loader, seeding, and device/dtype helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, recursively resolving any `extends:` base file."""
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if "extends" in cfg:
        base_rel = cfg.pop("extends")
        base_cfg = load_config(cfg_path.parent / base_rel)
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def resolve_device(device_cfg: str = "auto") -> torch.device:
    """Resolve device string ('auto', 'cuda', or 'cpu')."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def resolve_dtype(dtype_cfg: str = "float32") -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype_cfg not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_cfg!r}")
    return mapping[dtype_cfg]


def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent
