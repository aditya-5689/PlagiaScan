"""Configuration loading and runtime environment utilities."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import nltk
import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and return YAML configuration as a dictionary."""
    root = get_project_root()
    path = Path(config_path) if config_path is not None else root / "config.yaml"
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in config file: {path}")
    return config


def resolve_project_paths(config: dict[str, Any], root: Path | None = None) -> dict[str, Path]:
    """Resolve configured relative paths against the project root."""
    base = root if root is not None else get_project_root()
    raw_paths = config.get("paths", {})
    return {
        key: (Path(val) if Path(val).is_absolute() else (base / val))
        for key, val in raw_paths.items()
    }


def configure_runtime_env(config: dict[str, Any] | None = None) -> dict[str, str]:
    """Configure NLTK and Matplotlib runtime paths for reliable local execution."""
    root = get_project_root()
    cfg = config if config is not None else load_config(root / "config.yaml")
    paths = resolve_project_paths(cfg, root=root)

    nltk_dir = paths.get("nltk_data_dir")
    if nltk_dir is not None and nltk_dir.exists():
        nltk_str = str(nltk_dir)
        if nltk_str not in nltk.data.path:
            nltk.data.path.insert(0, nltk_str)
        os.environ.setdefault("NLTK_DATA", nltk_str)

    if "MPLCONFIGDIR" not in os.environ:
        mpl_cache = Path(tempfile.gettempdir()) / "plagiascan_mpl"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)

    return {
        "project_root": str(root),
        "nltk_data_dir": os.environ.get("NLTK_DATA", ""),
        "mplconfigdir": os.environ.get("MPLCONFIGDIR", ""),
    }
