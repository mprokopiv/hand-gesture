"""Shared config.yaml loading helper.

All pipeline stages read their parameters from the single root
``config.yaml`` (see CLAUDE.md → Repository Conventions → Configuration).
This module centralizes the load-and-parse logic so each stage does not
duplicate it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# src/hand_track/utils/config.py -> parents[3] is the repository root.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config.yaml"


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and parse the project's YAML configuration file.

    Args:
        config_path: Path to a YAML config file. Defaults to the
            repository root ``config.yaml``.

    Returns:
        The parsed configuration as a dictionary.
    """
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
