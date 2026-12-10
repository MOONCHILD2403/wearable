"""
Windowing Engine for Multi-Rate Wearable Sensor Streams (Phase A).
Provides sliding window slicing that strictly preserves native sampling rates,
timestamps, and per-sample quality masks.
"""

from typing import List, Tuple, Optional
import numpy as np
from src.sensor_record import ModalityWindow


def slice_into_modality_windows(
    modality: str,
    channel_names: List[str],
    timestamps_us: np.ndarray,
    data: np.ndarray,
    quality_mask: np.ndarray,
    window_sec: float = 2.0,
    overlap_sec: float = 1.0,
) -> List[ModalityWindow]:
    """
    Slices continuous time series into overlapping ModalityWindow objects.
    
    Args:
        modality: Modality name (e.g., 'accelerometer', 'eda')
        channel_names: List of channel names matching data columns
        timestamps_us: 1D array of monotonic timestamps in microseconds
        data: 2D array of numerical sensor measurements (N, C)
        quality_mask: 2D array of DataQuality integer codes (N, C)
        window_sec: Window length in seconds (default: 2.0s)
        overlap_sec: Window overlap in seconds (default: 1.0s)
    Returns:
        List of ModalityWindow objects
    """
    if len(timestamps_us) < 2:
        return []

    window_us = int(window_sec * 1e6)
    step_us = int((window_sec - overlap_sec) * 1e6)
    if step_us <= 0:
        raise ValueError(f"overlap_sec ({overlap_sec}) must be strictly less than window_sec ({window_sec})")

    start_ts = timestamps_us[0]
    max_ts = timestamps_us[-1]

    windows: List[ModalityWindow] = []
    curr_start_ts = start_ts

    while curr_start_ts + window_us <= max_ts:
        curr_end_ts = curr_start_ts + window_us

        # Find indices within [curr_start_ts, curr_end_ts)
        start_idx = np.searchsorted(timestamps_us, curr_start_ts, side="left")
        end_idx = np.searchsorted(timestamps_us, curr_end_ts, side="left")

        if end_idx > start_idx:
            w_ts = timestamps_us[start_idx:end_idx].copy()
            w_data = data[start_idx:end_idx].copy()
            w_mask = quality_mask[start_idx:end_idx].copy()

            win = ModalityWindow(
                modality=modality,
                channel_names=channel_names,
                timestamps_us=w_ts,
                data=w_data,
                quality_mask=w_mask,
            )
            windows.append(win)

        curr_start_ts += step_us

    return windows
