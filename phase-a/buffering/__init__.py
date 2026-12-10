"""
Buffering and Transmission Engine Package (Phase A - Step 3).
"""

from .circular_buffer import CircularModalityBuffer, WearableCircularBuffer
from .event_queue import EventQueue, CapturedEvent
from .transmission_policy import TransmissionBenchmark, TransmissionReport, compute_window_bytes

__all__ = [
    "CircularModalityBuffer",
    "WearableCircularBuffer",
    "EventQueue",
    "CapturedEvent",
    "TransmissionBenchmark",
    "TransmissionReport",
    "compute_window_bytes",
]
