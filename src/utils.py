"""Small utilities: config loading, seeding, device selection."""

from __future__ import annotations

import copy
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_preset(config: Dict[str, Any], presets_path: str, preset_name: Optional[str]) -> Dict[str, Any]:
    if not preset_name:
        return config
    presets = load_yaml(presets_path)
    if preset_name not in presets:
        raise KeyError(f"Preset '{preset_name}' not found in {presets_path}. "
                       f"Available: {sorted(presets.keys())}")
    return deep_merge(config, presets[preset_name])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(name: str) -> torch.device:
    name = (name or "auto").lower()
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")
