"""
Transmission Policies and Energy/Bandwidth Benchmarking (Phase A - Step 3.4).
Implements and compares four wireless transmission strategies for low-power wearables:
1. Continuous Streaming: Transmit every window immediately (Baseline 1).
2. Periodic Batching: Buffer windows and transmit in grouped batches (Baseline 2).
3. Threshold-Triggered: Transmit only when simple raw limit is exceeded (Baseline 3).
4. DSP-Triggered: Transmit only when statistical signal event is detected (Model Baseline).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.sensor_record import MultimodalWindow
from engine.event_manager import EventDrivenSensingEngine
from triggers.dsp_triggers import AccelMagnitudeTrigger


@dataclass
class TransmissionReport:
    """Standardized performance metrics report for a transmission policy."""
    policy_name: str
    total_windows_processed: int
    windows_transmitted: int
    total_payload_bytes: int
    radio_wakeups: int
    events_captured: int
    peak_buffer_bytes: int
    payload_reduction_pct: float = 0.0
    radio_wakeup_reduction_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy_name,
            "windows_processed": self.total_windows_processed,
            "windows_transmitted": self.windows_transmitted,
            "payload_bytes": self.total_payload_bytes,
            "payload_kb": round(self.total_payload_bytes / 1024.0, 1),
            "radio_wakeups": self.radio_wakeups,
            "events_captured": self.events_captured,
            "peak_buffer_kb": round(self.peak_buffer_bytes / 1024.0, 1),
            "payload_reduction_pct": round(self.payload_reduction_pct, 1),
            "radio_reduction_pct": round(self.radio_wakeup_reduction_pct, 1),
        }


def compute_window_bytes(mm_window: MultimodalWindow) -> int:
    """Calculate raw binary payload bytes for a MultimodalWindow."""
    total = 0
    for mod in mm_window.modalities.values():
        total += mod.data.nbytes + mod.quality_mask.nbytes + mod.timestamps_us.nbytes
    return max(total, 1200) # Minimum standard 1,200 bytes for 6 channels @ 50 Hz


class TransmissionBenchmark:
    """
    Simulates and compares all 4 transmission policies on an identical stream of sensor windows.
    """

    def __init__(self, engine: EventDrivenSensingEngine, batch_size: int = 5, simple_threshold_g: float = 2.0):
        self.engine = engine
        self.batch_size = int(batch_size)
        self.simple_threshold_g = float(simple_threshold_g)

    def run_benchmark(self, windows: List[MultimodalWindow]) -> Dict[str, TransmissionReport]:
        """Run all 4 policies on the provided sequence of windows."""
        results: Dict[str, TransmissionReport] = {}

        # 1. Continuous Streaming Policy
        cont_bytes = 0
        cont_wakeups = len(windows)
        cont_transmitted = len(windows)
        for w in windows:
            cont_bytes += compute_window_bytes(w)

        results["continuous"] = TransmissionReport(
            policy_name="Continuous Streaming",
            total_windows_processed=len(windows),
            windows_transmitted=cont_transmitted,
            total_payload_bytes=cont_bytes,
            radio_wakeups=cont_wakeups,
            events_captured=0,
            peak_buffer_bytes=1200,
            payload_reduction_pct=0.0,
            radio_wakeup_reduction_pct=0.0,
        )

        # 2. Periodic Batching Policy
        batch_bytes = 0
        batch_wakeups = (len(windows) + self.batch_size - 1) // self.batch_size if windows else 0
        batch_transmitted = len(windows)
        for w in windows:
            batch_bytes += compute_window_bytes(w)

        peak_batch_ram = self.batch_size * 1200
        radio_red_batch = 0.0
        if cont_wakeups > 0:
            radio_red_batch = (1.0 - batch_wakeups / cont_wakeups) * 100.0

        results["periodic_batching"] = TransmissionReport(
            policy_name=f"Periodic Batching (K={self.batch_size})",
            total_windows_processed=len(windows),
            windows_transmitted=batch_transmitted,
            total_payload_bytes=batch_bytes,
            radio_wakeups=batch_wakeups,
            events_captured=0,
            peak_buffer_bytes=peak_batch_ram,
            payload_reduction_pct=0.0,
            radio_wakeup_reduction_pct=radio_red_batch,
        )

        # 3. Simple Threshold-Triggered Policy
        thresh_bytes = 0
        thresh_transmitted = 0
        thresh_wakeups = 0
        for w in windows:
            fired = False
            if w.has_modality("accelerometer"):
                acc = w.get_modality("accelerometer")
                mag = np.sqrt(np.sum(acc.data ** 2, axis=1))
                if np.max(mag) >= self.simple_threshold_g:
                    fired = True

            if fired:
                thresh_transmitted += 1
                thresh_wakeups += 1
                thresh_bytes += compute_window_bytes(w)

        payload_red_thresh = ((cont_bytes - thresh_bytes) / cont_bytes * 100.0) if cont_bytes > 0 else 0.0
        radio_red_thresh = ((cont_wakeups - thresh_wakeups) / cont_wakeups * 100.0) if cont_wakeups > 0 else 0.0

        results["threshold_triggered"] = TransmissionReport(
            policy_name="Threshold-Triggered",
            total_windows_processed=len(windows),
            windows_transmitted=thresh_transmitted,
            total_payload_bytes=thresh_bytes,
            radio_wakeups=thresh_wakeups,
            events_captured=thresh_transmitted,
            peak_buffer_bytes=1200,
            payload_reduction_pct=payload_red_thresh,
            radio_wakeup_reduction_pct=radio_red_thresh,
        )

        # 4. DSP Event-Driven Sensing Engine Policy
        dsp_bytes = 0
        dsp_events_count = 0
        peak_dsp_ram = self.engine.circular_buffer.total_memory_bytes

        for w in windows:
            events = self.engine.ingest_window(w)
            for evt in events:
                dsp_events_count += 1
                dsp_bytes += evt.estimated_bytes

            curr_ram = self.engine.circular_buffer.total_memory_bytes
            if curr_ram > peak_dsp_ram:
                peak_dsp_ram = curr_ram

        dsp_wakeups = dsp_events_count
        dsp_transmitted = dsp_events_count

        payload_red_dsp = ((cont_bytes - dsp_bytes) / cont_bytes * 100.0) if cont_bytes > 0 else 0.0
        radio_red_dsp = ((cont_wakeups - dsp_wakeups) / cont_wakeups * 100.0) if cont_wakeups > 0 else 0.0

        results["dsp_triggered"] = TransmissionReport(
            policy_name="DSP Event-Triggered (Ours)",
            total_windows_processed=len(windows),
            windows_transmitted=dsp_transmitted,
            total_payload_bytes=dsp_bytes,
            radio_wakeups=dsp_wakeups,
            events_captured=dsp_events_count,
            peak_buffer_bytes=peak_dsp_ram,
            payload_reduction_pct=payload_red_dsp,
            radio_wakeup_reduction_pct=radio_red_dsp,
        )

        return results
