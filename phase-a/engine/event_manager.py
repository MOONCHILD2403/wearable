"""
Event-Driven Sensing Engine Manager (Phase A - Step 3.3).
Wires the Circular Buffer, DSP Trigger Engine, Event Merging/Cooldown, and Event Queue.
Simulates real-time embedded wearable intelligence prior to neural network inference.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.sensor_schema import SensorSchema
from src.sensor_record import MultimodalWindow
from buffering.circular_buffer import WearableCircularBuffer
from buffering.event_queue import EventQueue, CapturedEvent
from triggers.dsp_triggers import DSPTriggerEngine, TriggerEvent


class EventDrivenSensingEngine:
    """
    Main Event-Driven Sensing Controller.
    Coordinates continuous buffering, multi-modal signal triggers, event deduplication,
    pre/post-event context extraction, and transmission dispatch.
    """

    def __init__(
        self,
        schema: SensorSchema,
        trigger_engine: Optional[DSPTriggerEngine] = None,
        buffer_capacity_sec: float = 20.0,
        pre_event_sec: float = 5.0,
        post_event_sec: float = 2.0,
        event_cooldown_sec: float = 2.0,
        max_queue_size: int = 50,
    ):
        self.schema = schema
        self.trigger_engine = trigger_engine or DSPTriggerEngine()
        self.circular_buffer = WearableCircularBuffer(schema, max_duration_sec=buffer_capacity_sec)
        self.event_queue = EventQueue(max_queue_size=max_queue_size)

        self.pre_event_sec = float(pre_event_sec)
        self.post_event_sec = float(post_event_sec)
        self.cooldown_us = int(event_cooldown_sec * 1e6)

        self.last_event_ts_us: Optional[int] = None
        self.event_counter: int = 0
        self.pending_events: List[CapturedEvent] = []

    def ingest_window(self, mm_window: MultimodalWindow) -> List[CapturedEvent]:
        """
        Process incoming MultimodalWindow (e.g., 2.0-second sensor window):
        1. Store into circular rolling buffer.
        2. Evaluate DSP triggers.
        3. Check cooldown and handle overlapping triggers.
        4. Capture [T-5s, T+2s] contextual window.
        5. Push to transmission queue.
        Returns newly generated CapturedEvent objects (if any).
        """
        # 1. Store in rolling circular buffer
        self.circular_buffer.ingest_multimodal_window(mm_window)

        # 2. Evaluate DSP triggers on incoming window
        active_triggers = self.trigger_engine.evaluate_window(mm_window)
        if not active_triggers:
            return []

        # Find earliest trigger timestamp in this window
        earliest_ts = min(t.timestamp_us for t in active_triggers)

        # 3. Cooldown and Deduplication Policy
        if self.last_event_ts_us is not None:
            time_since_last = earliest_ts - self.last_event_ts_us
            if 0 <= time_since_last < self.cooldown_us:
                # Merge into existing event context instead of creating redundant event
                if self.pending_events:
                    latest = self.pending_events[-1]
                    for t in active_triggers:
                        if t.trigger_name not in latest.trigger_names:
                            latest.trigger_names.append(t.trigger_name)
                            latest.reasons.append(t.reason)
                return []

        # 4. Create new EventRecord
        self.event_counter += 1
        event_id = f"EVT_{self.event_counter:05d}"
        trigger_names = [t.trigger_name for t in active_triggers]
        reasons = [t.reason for t in active_triggers]
        is_critical = any(t.severity == "CRITICAL" for t in active_triggers)
        severity = "CRITICAL" if is_critical else ("WARNING" if any(t.severity == "WARNING" for t in active_triggers) else "INFO")

        # 5. Extract contextual [T - 5s, T + 2s] window from circular buffer
        context_win = self.circular_buffer.extract_event_context(
            event_timestamp_us=earliest_ts,
            pre_event_sec=self.pre_event_sec,
            post_event_sec=self.post_event_sec,
            event_id=event_id,
            label=mm_window.label,
            metadata={
                "trigger_reasons": reasons,
                "severity": severity,
            },
        )

        if context_win is None:
            # Fallback to current window if buffer does not have enough history yet
            context_win = mm_window

        captured = CapturedEvent(
            event_id=event_id,
            trigger_timestamp_us=earliest_ts,
            trigger_names=trigger_names,
            reasons=reasons,
            severity=severity,
            context_window=context_win,
            is_urgent=is_critical,
        )

        self.last_event_ts_us = earliest_ts
        self.pending_events.append(captured)
        self.event_queue.push(captured)

        return [captured]

    def get_metrics(self) -> Dict[str, Any]:
        """Return engine operational status and RAM consumption."""
        buf_summary = self.circular_buffer.get_summary()
        return {
            "total_events_captured": self.event_counter,
            "events_currently_queued": len(self.event_queue),
            "events_dropped": self.event_queue.total_dropped,
            "buffer_ram_kb": buf_summary["total_ram_kb"],
            "buffer_utilization_pct": buf_summary["utilization_percent"],
            "queued_ram_kb": round(self.event_queue.total_queued_bytes / 1024.0, 2),
        }
