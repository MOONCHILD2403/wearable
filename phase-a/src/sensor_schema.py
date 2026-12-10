"""
Sensor Schema Engine for Multimodal Wearable Intelligence (Phase A).
Provides type definitions, schema loading, and validation for multi-rate wearable sensor streams.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import yaml


class DataQuality(IntEnum):
    """
    Standardized per-sample and per-channel data quality codes.
    Distinguishes absent sensors from corrupted, clipped, or lost measurements.
    """
    VALID = 0        # Measurement is present, calibrated, and within dynamic range
    CLIPPED = 1      # Signal reached or exceeded dynamic range limit (ADC saturation)
    DEGRADED = 2     # High noise, motion artifact, poor skin contact, or low SNR
    DROPPED = 3      # Data dropped due to transport/bus packet loss or buffer overrun
    SENSOR_OFF = 4   # Hardware present but unpowered or on-demand stream inactive
    UNAVAILABLE = 5  # Sensor hardware not present in dataset or on target device


@dataclass(frozen=True)
class ChannelDef:
    """Definition of a single sensor channel."""
    name: str
    unit: str
    min_value: float
    max_value: float
    dtype: str = "float32"

    def is_within_range(self, val: float) -> bool:
        """Check if numerical value is within dynamic range limits."""
        return self.min_value <= val <= self.max_value


@dataclass
class ModalityDef:
    """Definition of a sensor modality (e.g., Accelerometer, PPG, EDA)."""
    name: str
    description: str
    sampling_rate_hz: float
    nominal_interval_us: int
    on_demand: bool = False
    contextual: bool = False
    channels: List[ChannelDef] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def channel_names(self) -> List[str]:
        return [c.name for c in self.channels]

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    def get_channel(self, channel_name: str) -> Optional[ChannelDef]:
        for ch in self.channels:
            if ch.name == channel_name:
                return ch
        return None


class SensorSchema:
    """
    Wearable Sensor Schema Manager.
    Loads and enforces the locked schema for multi-rate sensor acquisition,
    timestamp integrity, value bounds, and quality status tracking.
    """

    def __init__(self, raw_config: Dict[str, Any]):
        self.raw_config = raw_config
        self.version: str = raw_config.get("version", "1.0.0")
        self.device_profile: str = raw_config.get("device_profile", "idealized_wearable")
        self.max_jitter_percent: float = float(
            raw_config.get("timebase", {}).get("max_jitter_percent", 15.0)
        )
        self.modalities: Dict[str, ModalityDef] = {}
        self._parse_modalities(raw_config.get("modalities", {}))

    @classmethod
    def load_from_yaml(cls, yaml_path: Union[str, Path]) -> "SensorSchema":
        """Load schema from a YAML configuration file."""
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Schema YAML not found at: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(data)

    def _parse_modalities(self, mod_dict: Dict[str, Any]) -> None:
        """Parse raw modality dict into ModalityDef instances."""
        for mod_name, mod_info in mod_dict.items():
            channels: List[ChannelDef] = []
            for ch_info in mod_info.get("channels", []):
                channels.append(
                    ChannelDef(
                        name=ch_info["name"],
                        unit=ch_info.get("unit", ""),
                        min_value=float(ch_info.get("min_value", -1e6)),
                        max_value=float(ch_info.get("max_value", 1e6)),
                        dtype=ch_info.get("dtype", "float32"),
                    )
                )

            metadata = {}
            if "optical_metadata" in mod_info:
                metadata["optical_metadata"] = mod_info["optical_metadata"]

            mod_def = ModalityDef(
                name=mod_name,
                description=mod_info.get("description", ""),
                sampling_rate_hz=float(mod_info["sampling_rate_hz"]),
                nominal_interval_us=int(mod_info["nominal_interval_us"]),
                on_demand=bool(mod_info.get("on_demand", False)),
                contextual=bool(mod_info.get("contextual", False)),
                channels=channels,
                metadata=metadata,
            )
            self.modalities[mod_name] = mod_def

    def get_modality(self, name: str) -> ModalityDef:
        """Retrieve modality definition by name."""
        if name not in self.modalities:
            raise KeyError(f"Unknown modality '{name}'. Available: {list(self.modalities.keys())}")
        return self.modalities[name]

    def has_modality(self, name: str) -> bool:
        """Check whether schema defines the specified modality."""
        return name in self.modalities

    def list_modalities(self) -> List[str]:
        """Return list of all modality names in schema."""
        return list(self.modalities.keys())

    def validate_timestamp_delta(
        self,
        modality_name: str,
        current_ts_us: int,
        prev_ts_us: Optional[int]
    ) -> Tuple[bool, Optional[str]]:
        """
        Validates timestamp ordering and jitter for a given modality.
        Returns:
            (is_valid, error_reason)
        """
        if prev_ts_us is None:
            return True, None

        delta_us = current_ts_us - prev_ts_us
        if delta_us <= 0:
            return False, f"Non-monotonic timestamp: prev={prev_ts_us} us, curr={current_ts_us} us (delta={delta_us})"

        mod = self.get_modality(modality_name)
        nominal_us = mod.nominal_interval_us
        jitter_us = abs(delta_us - nominal_us)
        jitter_pct = (jitter_us / nominal_us) * 100.0

        if jitter_pct > self.max_jitter_percent:
            return False, (
                f"Sampling jitter exceeded threshold for {modality_name}: "
                f"delta={delta_us} us vs nominal={nominal_us} us ({jitter_pct:.1f}% > {self.max_jitter_percent}%)"
            )

        return True, None

    def evaluate_sample_quality(
        self,
        modality_name: str,
        values: Dict[str, float],
        sensor_present: bool = True,
        sensor_active: bool = True,
    ) -> Dict[str, DataQuality]:
        """
        Evaluates data quality codes for all channels of a sample.
        Args:
            modality_name: Modality identifier
            values: Mapping from channel name to numeric value
            sensor_present: Whether hardware is equipped
            sensor_active: Whether sensor is powered and streaming
        Returns:
            Mapping from channel name to DataQuality enum
        """
        mod = self.get_modality(modality_name)
        quality_map: Dict[str, DataQuality] = {}

        if not sensor_present:
            for ch in mod.channels:
                quality_map[ch.name] = DataQuality.UNAVAILABLE
            return quality_map

        if not sensor_active or (mod.on_demand and not sensor_active):
            for ch in mod.channels:
                quality_map[ch.name] = DataQuality.SENSOR_OFF
            return quality_map

        for ch in mod.channels:
            if ch.name not in values:
                quality_map[ch.name] = DataQuality.DROPPED
                continue

            val = values[ch.name]
            if val is None:
                quality_map[ch.name] = DataQuality.DROPPED
            elif not ch.is_within_range(val):
                quality_map[ch.name] = DataQuality.CLIPPED
            else:
                quality_map[ch.name] = DataQuality.VALID

        return quality_map
