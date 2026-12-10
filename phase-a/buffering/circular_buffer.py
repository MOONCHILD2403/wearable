"""
Multi-Modal Circular Buffer for Wearable Sensor Intelligence (Phase A - Step 3.1).
Maintains a 20-second rolling history across heterogeneous sampling rates in local memory.
Preserves 5-second pre-event and 2-second post-event spans upon trigger firing.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.sensor_schema import SensorSchema, DataQuality
from src.sensor_record import ModalityWindow, MultimodalWindow


class CircularModalityBuffer:
    """
    Circular ring buffer for a single modality stream.
    Retains up to max_duration_sec of time-series data with exact timestamps and quality masks.
    Automatically handles 50% overlapping windows by deduplicating already-buffered timestamps.
    """

    def __init__(self, modality: str, channel_names: Optional[List[str]] = None, max_duration_sec: float = 20.0):
        self.modality = modality
        self.channel_names = list(channel_names) if channel_names else []
        self.max_duration_sec = float(max_duration_sec)
        self.max_duration_us = int(max_duration_sec * 1e6)

        self.timestamps_us: np.ndarray = np.empty((0,), dtype=np.int64)
        self.data: np.ndarray = np.empty((0, len(self.channel_names)), dtype=np.float32)
        self.quality_mask: np.ndarray = np.empty((0, len(self.channel_names)), dtype=np.uint8)

    def append(self, timestamps_us: np.ndarray, data: np.ndarray, quality_mask: np.ndarray, channel_names: Optional[List[str]] = None) -> None:
        """Append new measurements, discarding overlapping timestamps, and evict older data."""
        ts = np.asarray(timestamps_us, dtype=np.int64)
        d = np.asarray(data, dtype=np.float32)
        q = np.asarray(quality_mask, dtype=np.uint8)

        if d.ndim == 1:
            d = d.reshape(-1, 1)
        if q.ndim == 1:
            q = q.reshape(-1, 1)

        if channel_names:
            self.channel_names = list(channel_names)

        if len(self.timestamps_us) == 0:
            self.timestamps_us = ts
            self.data = d
            self.quality_mask = q
        else:
            # Deduplicate overlapping samples (only append samples strictly after latest timestamp)
            latest_ts = self.timestamps_us[-1]
            new_idx = np.searchsorted(ts, latest_ts, side="right")
            if new_idx >= len(ts):
                return # All incoming samples are already buffered

            ts = ts[new_idx:]
            d = d[new_idx:]
            q = q[new_idx:]

            self.timestamps_us = np.concatenate([self.timestamps_us, ts])
            self.data = np.concatenate([self.data, d], axis=0)
            self.quality_mask = np.concatenate([self.quality_mask, q], axis=0)

        # Evict samples older than (latest_ts - max_duration_us)
        latest_ts = self.timestamps_us[-1]
        cutoff_ts = latest_ts - self.max_duration_us
        keep_idx = np.searchsorted(self.timestamps_us, cutoff_ts, side="left")

        if keep_idx > 0:
            self.timestamps_us = self.timestamps_us[keep_idx:]
            self.data = self.data[keep_idx:]
            self.quality_mask = self.quality_mask[keep_idx:]

    def append_window(self, window: ModalityWindow) -> None:
        """Append a ModalityWindow to this buffer."""
        if window.modality != self.modality:
            raise ValueError(f"Modality mismatch: {window.modality} != {self.modality}")
        self.append(window.timestamps_us, window.data, window.quality_mask, channel_names=window.channel_names)

    def extract_time_slice(self, start_us: int, end_us: int) -> Optional[ModalityWindow]:
        """Extract slice spanning [start_us, end_us)."""
        if len(self.timestamps_us) == 0:
            return None

        s_idx = np.searchsorted(self.timestamps_us, start_us, side="left")
        e_idx = np.searchsorted(self.timestamps_us, end_us, side="left")

        if e_idx <= s_idx:
            return None

        return ModalityWindow(
            modality=self.modality,
            channel_names=self.channel_names,
            timestamps_us=self.timestamps_us[s_idx:e_idx].copy(),
            data=self.data[s_idx:e_idx].copy(),
            quality_mask=self.quality_mask[s_idx:e_idx].copy(),
        )

    @property
    def num_samples(self) -> int:
        return len(self.timestamps_us)

    @property
    def duration_seconds(self) -> float:
        if self.num_samples < 2:
            return 0.0
        return float(self.timestamps_us[-1] - self.timestamps_us[0]) / 1e6

    @property
    def memory_bytes(self) -> int:
        """Estimate memory consumption of raw data in RAM."""
        return int(
            self.timestamps_us.nbytes +
            self.data.nbytes +
            self.quality_mask.nbytes
        )


class WearableCircularBuffer:
    """
    Multimodal Rolling Circular Buffer.
    Maintains synchronized continuous history of all active sensor modalities up to 20 seconds.
    Supports capturing pre-event (5s) and post-event (2s) windows across all modalities.
    """

    def __init__(self, schema: SensorSchema, max_duration_sec: float = 20.0):
        self.schema = schema
        self.max_duration_sec = float(max_duration_sec)
        self.buffers: Dict[str, CircularModalityBuffer] = {}

        # Initialize buffers for all registered continuous modalities
        for mod_name, mod_def in schema.modalities.items():
            self.buffers[mod_name] = CircularModalityBuffer(
                modality=mod_name,
                channel_names=mod_def.channel_names,
                max_duration_sec=max_duration_sec,
            )

    def ingest_multimodal_window(self, mm_window: MultimodalWindow) -> None:
        """Ingest a 2-second MultimodalWindow into the rolling circular buffer."""
        for mod_name, mod_win in mm_window.modalities.items():
            if mod_name not in self.buffers:
                self.buffers[mod_name] = CircularModalityBuffer(
                    modality=mod_name,
                    channel_names=mod_win.channel_names,
                    max_duration_sec=self.max_duration_sec,
                )
            self.buffers[mod_name].append_window(mod_win)

    def extract_event_context(
        self,
        event_timestamp_us: int,
        pre_event_sec: float = 5.0,
        post_event_sec: float = 2.0,
        event_id: str = "evt_001",
        label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[MultimodalWindow]:
        """
        Preserve 5 seconds before the event and 2 seconds after the event.
        Extracts a unified MultimodalWindow spanning [T - 5s, T + 2s] (7-second window).
        """
        start_us = event_timestamp_us - int(pre_event_sec * 1e6)
        end_us = event_timestamp_us + int(post_event_sec * 1e6)

        evt_win = MultimodalWindow(
            window_id=event_id,
            start_time_us=start_us,
            end_time_us=end_us,
            label=label,
            metadata=metadata or {},
        )

        has_data = False
        for mod_name, buf in self.buffers.items():
            slice_win = buf.extract_time_slice(start_us, end_us)
            if slice_win is not None:
                evt_win.add_modality(slice_win)
                has_data = True

        return evt_win if has_data else None

    @property
    def total_memory_bytes(self) -> int:
        """Total memory consumed by circular buffer across all modalities in RAM."""
        return sum(b.memory_bytes for b in self.buffers.values())

    @property
    def buffer_utilization_percent(self) -> float:
        """Percentage of maximum 20-second capacity currently stored."""
        if not self.buffers:
            return 0.0
        max_dur = max(b.duration_seconds for b in self.buffers.values())
        return min(100.0, (max_dur / self.max_duration_sec) * 100.0)

    def get_summary(self) -> Dict[str, Any]:
        """Summary of buffer statistics for monitoring on resource-constrained MCU."""
        return {
            "max_duration_sec": self.max_duration_sec,
            "utilization_percent": round(self.buffer_utilization_percent, 1),
            "total_ram_bytes": self.total_memory_bytes,
            "total_ram_kb": round(self.total_memory_bytes / 1024.0, 2),
            "modality_samples": {m: b.num_samples for m, b in self.buffers.items() if b.num_samples > 0},
        }
