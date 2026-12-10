"""
Event Queue and Priority Transmission Buffer (Phase A - Step 3.3).
Buffers detected events with pre/post-event sensor windows and urgency prioritization.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from collections import deque

from src.sensor_record import MultimodalWindow


@dataclass
class CapturedEvent:
    """An event containing contextual pre/post sensor data captured from circular buffer."""
    event_id: str
    trigger_timestamp_us: int
    trigger_names: List[str]
    reasons: List[str]
    severity: str                   # 'INFO', 'WARNING', 'CRITICAL'
    context_window: MultimodalWindow # Spans [T - 5s, T + 2s] (7-second context)
    is_urgent: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def estimated_bytes(self) -> int:
        """Estimate payload size in bytes for wireless transmission."""
        total = 0
        for mod in self.context_window.modalities.values():
            total += mod.data.nbytes + mod.quality_mask.nbytes + mod.timestamps_us.nbytes
        return total


class EventQueue:
    """
    Queue holding captured events waiting for wireless transmission.
    Supports urgent event fast-path and queue capacity limits.
    """

    def __init__(self, max_queue_size: int = 50):
        self.max_queue_size = max_queue_size
        self.queue: deque[CapturedEvent] = deque(maxlen=max_queue_size)
        self.total_enqueued = 0
        self.total_dropped = 0

    def push(self, event: CapturedEvent) -> bool:
        """
        Push event to queue. If event is urgent, place it at the front.
        Returns True if enqueued, False if dropped due to buffer overrun.
        """
        if len(self.queue) >= self.max_queue_size:
            # Overrun: drop oldest non-urgent event or reject
            self.total_dropped += 1
            return False

        if event.is_urgent:
            self.queue.appendleft(event)
        else:
            self.queue.append(event)

        self.total_enqueued += 1
        return True

    def pop_batch(self, max_batch_size: int = 5) -> List[CapturedEvent]:
        """Extract up to max_batch_size events for transmission."""
        batch: List[CapturedEvent] = []
        while self.queue and len(batch) < max_batch_size:
            batch.append(self.queue.popleft())
        return batch

    def peek_has_urgent(self) -> bool:
        """True if top event in queue is marked urgent."""
        return bool(self.queue and self.queue[0].is_urgent)

    def __len__(self) -> int:
        return len(self.queue)

    @property
    def total_queued_bytes(self) -> int:
        return sum(e.estimated_bytes for e in self.queue)
