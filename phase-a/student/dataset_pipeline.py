"""Adapter-backed UCI HAR loading, grouped splits, and mask-aware normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from preprocessing.uci_har_adapter import UciHarAdapter
from src.sensor_record import MultimodalWindow
from src.sensor_schema import DataQuality, SensorSchema
from .config import ACTIVITY_CLASSES, INPUT_SAMPLES, SEED, TEST_SUBJECT_RATIO, VALIDATION_RATIO_OF_REMAINING


@dataclass
class DatasetSplit:
    x: np.ndarray
    y: np.ndarray
    subjects: list[str]
    window_subjects: list[str] | None = None


def split_subjects(adapter: UciHarAdapter, seed: int = SEED) -> dict[str, list[str]]:
    """Return disjoint participant groups for train, validation, and test."""
    train_and_validation, test = adapter.train_test_split_by_subject(TEST_SUBJECT_RATIO, seed)
    rng = np.random.RandomState(seed + 1)
    remaining = list(train_and_validation)
    rng.shuffle(remaining)
    n_validation = max(1, int(round(len(remaining) * VALIDATION_RATIO_OF_REMAINING)))
    validation = sorted(remaining[:n_validation])
    train = sorted(remaining[n_validation:])
    groups = {"train": train, "validation": validation, "test": sorted(test)}
    if set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test):
        raise RuntimeError("Participant leakage across dataset partitions")
    return groups


def _window_to_array(window: MultimodalWindow) -> np.ndarray:
    values = []
    masks = []
    for modality in ("accelerometer", "gyroscope"):
        data = window.get_modality(modality)
        if data is None:
            raise ValueError(f"UCI HAR window {window.window_id} is missing {modality}")
        valid = data.quality_mask == DataQuality.VALID
        signal = np.where(valid, data.data, 0.0).astype(np.float32)
        values.append(signal)
        masks.append(valid.astype(np.float32))
    result = np.concatenate(values + masks, axis=1)
    if result.shape != (INPUT_SAMPLES, 12):
        raise ValueError(f"Unexpected UCI HAR input shape {result.shape}; expected (100, 12)")
    return result


def load_split(adapter: UciHarAdapter, subjects: Iterable[str], name: str = "split") -> DatasetSplit:
    class_to_index = {label: i for i, label in enumerate(ACTIVITY_CLASSES)}
    xs: list[np.ndarray] = []
    ys: list[int] = []
    used_subjects: list[str] = []
    window_subjects: list[str] = []
    for participant in sorted(subjects):
        windows = adapter.load_participant_windows(participant, window_sec=2.0, overlap_sec=1.0)
        for window in windows:
            if window.label not in class_to_index:
                continue
            xs.append(_window_to_array(window))
            ys.append(class_to_index[window.label])
            used_subjects.append(participant)
            window_subjects.append(participant)
    if not xs:
        raise ValueError(f"No UCI HAR windows loaded for {name}")
    return DatasetSplit(
        np.stack(xs), np.asarray(ys, dtype=np.int64), sorted(set(used_subjects)), window_subjects
    )


def normalize_from_training(train: DatasetSplit, *other_splits: DatasetSplit) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-signal-channel z-score stats on valid training samples only."""
    signal = train.x[:, :, :6]
    valid = train.x[:, :, 6:12] > 0.5
    counts = valid.sum(axis=(0, 1)).clip(min=1)
    means = (signal * valid).sum(axis=(0, 1)) / counts
    variances = (((signal - means) ** 2) * valid).sum(axis=(0, 1)) / counts
    scales = np.sqrt(variances).clip(min=1e-6)
    for split in (train, *other_splits):
        raw = split.x[:, :, :6]
        masks = split.x[:, :, 6:12]
        split.x[:, :, :6] = np.where(masks > 0.5, (raw - means) / scales, 0.0)
    return means.astype(np.float32), scales.astype(np.float32)


def make_adapter(raw_root: Path, schema_path: Path) -> UciHarAdapter:
    schema = SensorSchema.load_from_yaml(schema_path)
    return UciHarAdapter(Path(raw_root) / "uci_har", schema)
