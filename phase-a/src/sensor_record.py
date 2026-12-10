"""
Sensor Record and Window Data Structures for Multimodal Wearables (Phase A).
Provides structured representation for time-series windows, quality masks, and validation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
import numpy as np

from .sensor_schema import SensorSchema, DataQuality, ModalityDef


@dataclass
class SensorSample:
    """A single-point acquisition from a sensor modality."""
    modality: str
    timestamp_us: int
    values: Dict[str, float]
    quality: Dict[str, DataQuality] = field(default_factory=dict)

    def is_valid(self) -> bool:
        """True if all channels in this sample have DataQuality.VALID."""
        if not self.quality:
            return True
        return all(q == DataQuality.VALID for q in self.quality.values())


@dataclass
class ModalityWindow:
    """
    Continuous temporal window for a single modality.
    Maintains parallel arrays for timestamps, multi-channel numerical values,
    and per-sample per-channel data quality codes.
    """
    modality: str
    channel_names: List[str]
    timestamps_us: np.ndarray        # Shape: (N,), dtype: uint64 / int64
    data: np.ndarray                 # Shape: (N, C), dtype: float32
    quality_mask: np.ndarray         # Shape: (N, C), dtype: uint8 storing DataQuality values

    def __post_init__(self):
        # Ensure numpy array types and dimension alignment
        self.timestamps_us = np.asarray(self.timestamps_us, dtype=np.int64)
        self.data = np.asarray(self.data, dtype=np.float32)
        self.quality_mask = np.asarray(self.quality_mask, dtype=np.uint8)

        if self.data.ndim == 1:
            self.data = self.data.reshape(-1, 1)
        if self.quality_mask.ndim == 1:
            self.quality_mask = self.quality_mask.reshape(-1, 1)

        N, C = self.data.shape
        if len(self.timestamps_us) != N:
            raise ValueError(f"Length mismatch: {len(self.timestamps_us)} timestamps vs {N} data rows")
        if len(self.channel_names) != C:
            raise ValueError(f"Channel mismatch: {len(self.channel_names)} channel names vs {C} data columns")
        if self.quality_mask.shape != (N, C):
            raise ValueError(f"Quality mask shape {self.quality_mask.shape} != data shape {(N, C)}")

    @property
    def num_samples(self) -> int:
        return len(self.timestamps_us)

    @property
    def num_channels(self) -> int:
        return len(self.channel_names)

    @property
    def duration_seconds(self) -> float:
        if self.num_samples < 2:
            return 0.0
        return float(self.timestamps_us[-1] - self.timestamps_us[0]) / 1e6

    @property
    def effective_sampling_rate(self) -> float:
        dur = self.duration_seconds
        if dur <= 0.0 or self.num_samples < 2:
            return 0.0
        return (self.num_samples - 1) / dur

    def get_channel_data(self, name: str) -> np.ndarray:
        """Extract 1D array for named channel."""
        idx = self.channel_names.index(name)
        return self.data[:, idx]

    def get_channel_quality(self, name: str) -> np.ndarray:
        """Extract 1D quality code array for named channel."""
        idx = self.channel_names.index(name)
        return self.quality_mask[:, idx]

    def valid_fraction(self) -> float:
        """Calculate proportion of valid measurements across all channels in window."""
        if self.quality_mask.size == 0:
            return 0.0
        return float(np.mean(self.quality_mask == DataQuality.VALID))

    def is_completely_valid(self) -> bool:
        """True if every sample and channel is marked DataQuality.VALID."""
        return bool(np.all(self.quality_mask == DataQuality.VALID))

    def validate(self, schema: SensorSchema) -> List[str]:
        """
        Validate window against locked SensorSchema specification.
        Returns list of validation warning/error strings (empty list if fully valid).
        """
        issues: List[str] = []
        if not schema.has_modality(self.modality):
            return [f"Modality '{self.modality}' not registered in schema"]

        mod_def = schema.get_modality(self.modality)

        # 1. Channel count & naming check
        if self.channel_names != mod_def.channel_names:
            issues.append(
                f"Channel names {self.channel_names} do not match schema {mod_def.channel_names}"
            )

        # 2. Timestamp monotonicity and jitter check
        if self.num_samples > 1:
            diffs = np.diff(self.timestamps_us)
            if np.any(diffs <= 0):
                issues.append("Found non-monotonic or duplicate timestamps")

            nominal = mod_def.nominal_interval_us
            jitter_pcts = np.abs(diffs - nominal) / nominal * 100.0
            bad_jitter_count = np.sum(jitter_pcts > schema.max_jitter_percent)
            if bad_jitter_count > 0:
                issues.append(
                    f"{bad_jitter_count}/{len(diffs)} timestamp intervals exceeded jitter threshold ({schema.max_jitter_percent}%)"
                )

        # 3. Dynamic range / clipping check
        for c_idx, ch_def in enumerate(mod_def.channels):
            col = self.data[:, c_idx]
            clipped_high = col > ch_def.max_value
            clipped_low = col < ch_def.min_value
            clipped_total = np.sum(clipped_high | clipped_low)
            if clipped_total > 0:
                issues.append(
                    f"Channel '{ch_def.name}' has {clipped_total} values outside dynamic range [{ch_def.min_value}, {ch_def.max_value}]"
                )

        return issues


class MultimodalWindow:
    """
    Multimodal Wearable Window Container.
    Holds multi-rate modality windows over a shared time interval,
    along with task labels and contextual metadata.
    """

    def __init__(
        self,
        window_id: str,
        start_time_us: int,
        end_time_us: int,
        label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.window_id = window_id
        self.start_time_us = start_time_us
        self.end_time_us = end_time_us
        self.label = label
        self.metadata = metadata or {}
        self.modalities: Dict[str, ModalityWindow] = {}

    def add_modality(self, window: ModalityWindow) -> None:
        """Add a modality window to this multimodal container."""
        self.modalities[window.modality] = window

    def get_modality(self, name: str) -> Optional[ModalityWindow]:
        """Get modality window if present."""
        return self.modalities.get(name)

    def has_modality(self, name: str) -> bool:
        """Check if modality window is present."""
        return name in self.modalities

    @property
    def duration_seconds(self) -> float:
        return float(self.end_time_us - self.start_time_us) / 1e6

    def list_modalities(self) -> List[str]:
        return list(self.modalities.keys())

    def validate(self, schema: SensorSchema) -> Dict[str, List[str]]:
        """Validate all modalities within this multimodal window."""
        results: Dict[str, List[str]] = {}
        for mod_name, mod_win in self.modalities.items():
            issues = mod_win.validate(schema)
            if issues:
                results[mod_name] = issues
        return results

    def overall_validity_ratio(self) -> float:
        """Compute average valid data ratio across all contained modalities."""
        if not self.modalities:
            return 0.0
        return float(np.mean([m.valid_fraction() for m in self.modalities.values()]))
