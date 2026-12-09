"""Read the YAML settings file of the training job. Ready; do not change it."""
from __future__ import annotations

from pathlib import Path

import yaml

REQUIRED_SECTIONS = ("seed", "data", "features", "model", "artifacts")


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"config {path} is empty or not a mapping of sections")
    missing = [name for name in REQUIRED_SECTIONS if name not in config]
    if missing:
        raise ValueError(f"config {path} is missing: {', '.join(missing)}")
    return config
