"""Load YAML configuration with path resolution."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from src.paths import project_root


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    root = project_root()
    cfg_path = Path(path) if path else root / "configs" / "default.yaml"
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    with cfg_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = deepcopy(cfg)
    cfg["_project_root"] = root
    cfg["_config_path"] = str(cfg_path)
    return _resolve_paths(cfg, root)


def _resolve_paths(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    data = cfg.get("data", {})
    for key in ("raw_csv",):
        if key in data and data[key]:
            p = Path(data[key])
            if not p.is_absolute():
                data[key] = str(root / p)
    out = cfg.get("output", {})
    for key in ("metrics_path", "decisions_path", "impact_path", "simulation_path"):
        if key in out and out[key]:
            p = Path(out[key])
            if not p.is_absolute():
                out[key] = str(root / p)
    return cfg
