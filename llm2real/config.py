"""Configuration loading with defaults."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from llm2real import DEFAULT_ASSETS, PROJECT_ROOT

DEFAULTS: dict[str, Any] = {
    "robot": {
        "backend": "sim",
        "left": {"port": "can1", "max_relative_target": 5.0},
        "right": {"port": "can0", "max_relative_target": 5.0},
        "follower_kwargs": {},
    },
    "cameras": {},
    "safety": {
        "max_speed_deg_s": 30.0,
        "max_gripper_speed_deg_s": 60.0,
        "max_move_deg": 45.0,
        "enforce_workspace": True,
        "workspace_margin_deg": 10.0,
        "abort_tracking_error_deg": 20.0,
        "confirm_motions": False,
        "control_hz": 50.0,
    },
    "images": {"max_width": 640, "jpeg_quality": 70},
    "server": {"host": "127.0.0.1", "port": 8765, "token": None},
    "assets": str(DEFAULT_ASSETS),
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, **overrides: Any) -> dict:
    """Load a YAML config on top of the defaults. Relative asset paths resolve to the project root."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    cfg = _merge(cfg, overrides)
    assets = Path(cfg["assets"])
    cfg["assets"] = str(assets if assets.is_absolute() else PROJECT_ROOT / assets)
    return cfg


def load_profile(assets: str | Path) -> dict:
    """Load ``profile.json`` written by ``llm2real analyze``."""
    path = Path(assets) / "profile.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `llm2real analyze` first")
    return json.loads(path.read_text())
