"""Resolve dataset source paths from config with optional environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


PHASE_A_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PHASE_A_ROOT / "config" / "dataset_sources.yaml"


def load_dataset_sources(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    sources = config["datasets"]

    for dataset, variable, key in (
        ("bidsleep", "BIDSLEEP_ROOT", "root"),
        ("ppg_dalia", "PPG_DALIA_ARCHIVE", "archive"),
    ):
        override = os.environ.get(variable)
        if override:
            sources[dataset][key] = override

    for dataset, key in (("uci_har", "root"), ("pamap2", "root"), ("wesad", "root")):
        value = Path(sources[dataset][key])
        sources[dataset][key] = str(value if value.is_absolute() else PHASE_A_ROOT.parent / value)

    return sources


def source_path(dataset: str, key: str | None = None, config_path: Path = CONFIG_PATH) -> Path:
    sources = load_dataset_sources(config_path)
    if key is None:
        key = "root" if "root" in sources[dataset] else "archive"
    return Path(sources[dataset][key])
