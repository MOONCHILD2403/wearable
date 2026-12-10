"""Chunked ECG R-peak detection and window-level HR reference extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.sensor_schema import DataQuality


@dataclass(frozen=True)
class HeartRateReference:
    bpm: float | None
    quality: int
    accepted_intervals: int
    valid_interval_fraction: float


def detect_rpeaks_chunked(
    ecg: np.ndarray,
    sampling_rate_hz: float = 700.0,
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 2.0,
) -> np.ndarray:
    """Detect QRS peaks in bounded chunks; return global sample indices.

    The detector applies a 5--25 Hz Butterworth bandpass and a minimum 0.30 s
    peak distance. It does not interpolate across missing samples. Chunks with
    too little finite data are skipped, leaving HR targets unavailable there.
    This is a reproducible candidate detector, not clinical ECG interpretation.
    """
    signal = np.asarray(ecg).reshape(-1)
    if sampling_rate_hz <= 0 or chunk_seconds <= 0 or overlap_seconds < 0:
        raise ValueError("Invalid ECG sampling or chunk configuration")
    chunk_size = max(int(round(chunk_seconds * sampling_rate_hz)), int(sampling_rate_hz * 4))
    overlap = int(round(overlap_seconds * sampling_rate_hz))
    step = max(1, chunk_size - 2 * overlap)
    min_distance = max(1, int(round(0.30 * sampling_rate_hz)))
    sos = butter(3, (5.0, 25.0), btype="bandpass", fs=sampling_rate_hz, output="sos")
    detected: list[np.ndarray] = []

    for core_start in range(0, len(signal), step):
        core_end = min(core_start + step, len(signal))
        read_start = max(0, core_start - overlap)
        read_end = min(len(signal), core_end + overlap)
        chunk = signal[read_start:read_end]
        if np.count_nonzero(np.isfinite(chunk)) < int(3 * sampling_rate_hz):
            continue

        finite = np.isfinite(chunk)
        # Process contiguous finite regions independently. This avoids turning
        # missing values into zero-valued ECG measurements.
        edges = np.diff(np.r_[False, finite, False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        peaks_for_core: list[np.ndarray] = []
        for run_start, run_end in zip(starts, ends):
            run = chunk[run_start:run_end]
            if len(run) < int(3 * sampling_rate_hz):
                continue
            try:
                filtered = sosfiltfilt(sos, np.asarray(run, dtype=np.float64))
            except ValueError:
                continue
            polarity = -1.0 if abs(np.percentile(filtered, 0.5)) > abs(np.percentile(filtered, 99.5)) else 1.0
            filtered *= polarity
            scale = float(np.median(np.abs(filtered - np.median(filtered))))
            # A conservative six-MAD prominence rejected T-wave/noise peaks on
            # the PPG-DaLiA ECG reference while retaining its corrected QRS set.
            prominence = max(scale * 6.0, np.finfo(np.float64).eps * 100)
            candidates, _ = find_peaks(filtered, distance=min_distance, prominence=prominence)
            global_candidates = read_start + run_start + candidates
            keep = (global_candidates >= core_start) & (global_candidates < core_end)
            if np.any(keep):
                peaks_for_core.append(global_candidates[keep])
        if peaks_for_core:
            detected.append(np.concatenate(peaks_for_core).astype(np.int64, copy=False))

    if not detected:
        return np.empty((0,), dtype=np.int64)
    peaks = np.sort(np.concatenate(detected))
    return peaks[np.r_[True, np.diff(peaks) > 0]]


def hr_reference_for_window(
    rpeaks: np.ndarray,
    start_sample: int,
    end_sample: int,
    sampling_rate_hz: float = 700.0,
    min_intervals: int = 2,
    plausible_bpm: tuple[float, float] = (30.0, 220.0),
) -> HeartRateReference:
    """Return median valid instantaneous HR; invalid/insufficient targets stay unavailable."""
    peaks = np.asarray(rpeaks, dtype=np.int64)
    if end_sample <= start_sample or len(peaks) < 2:
        return HeartRateReference(None, int(DataQuality.UNAVAILABLE), 0, 0.0)
    guard = int(round(2.0 * sampling_rate_hz))
    nearby = peaks[(peaks >= start_sample - guard) & (peaks <= end_sample + guard)]
    if len(nearby) < 2:
        return HeartRateReference(None, int(DataQuality.UNAVAILABLE), 0, 0.0)
    rr = np.diff(nearby)
    midpoints = (nearby[:-1] + nearby[1:]) / 2.0
    within_window = (midpoints >= start_sample) & (midpoints < end_sample)
    bpm = 60.0 * sampling_rate_hz / rr.astype(np.float64)
    plausible = (within_window & np.isfinite(bpm)
                 & (bpm >= plausible_bpm[0]) & (bpm <= plausible_bpm[1]))
    fraction = float(np.mean(plausible)) if len(plausible) else 0.0
    accepted = bpm[plausible]
    if len(accepted) < min_intervals:
        return HeartRateReference(None, int(DataQuality.UNAVAILABLE), int(len(accepted)), fraction)
    quality = DataQuality.VALID if fraction >= 0.75 else DataQuality.DEGRADED
    return HeartRateReference(float(np.median(accepted)), int(quality), int(len(accepted)), fraction)


def match_peaks(reference: np.ndarray, detected: np.ndarray, tolerance_samples: int) -> dict[str, float | int]:
    """One-to-one nearest peak matching for detector feasibility checks."""
    ref = np.asarray(reference, dtype=np.int64)
    pred = np.asarray(detected, dtype=np.int64)
    if len(ref) == 0 or len(pred) == 0:
        return {"matched": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    i = j = matched = 0
    while i < len(ref) and j < len(pred):
        delta = int(pred[j]) - int(ref[i])
        if abs(delta) <= tolerance_samples:
            matched += 1
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    precision = matched / len(pred)
    recall = matched / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"matched": matched, "precision": precision, "recall": recall, "f1": f1}
