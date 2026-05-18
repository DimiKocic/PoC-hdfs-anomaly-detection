"""
sessionizer.py
--------------
Phase 2 — Incident Sessionizer

Subscribes to "raw_events" from the bus.
Each event now carries a clean event_id (E1...E29 or UNK)
matched in real time by the replayer against Drain templates.

Groups events by block_id into fixed-size windows.
Publishes each completed window as a session to "sessions" topic.

Published message on topic "sessions":
{
    "block_id": str,
    "sequence": list[str],   # e.g. ["E5", "E22", "E11", ...]
    "window":   int,         # window number for this block (1, 2, 3...)
    "size":     int
}
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from message_bus import bus


class Sessionizer:
    """
    Groups live events from the bus into block sessions.

    Parameters
    ----------
    window_size : int
        Publish a session every time a block accumulates this many events.
    """

    def __init__(self, window_size: int = 20):
        self.window_size = window_size

        # block_id -> accumulated event_ids so far
        self._buffers:       dict[str, list[str]] = defaultdict(list)
        # block_id -> how many windows published
        self._window_counts: dict[str, int]       = defaultdict(int)

        # Stats
        self.events_received  = 0
        self.sessions_closed  = 0
        self.unique_blocks    = 0
        self.still_open       = 0

    async def run(self) -> None:
        queue = bus.subscribe("raw_events")
        print(f"[Sessionizer] Listening on raw_events (window={self.window_size})...")

        while True:
            event = await queue.get()

            # EOF — flush partial buffers then propagate sentinel
            if event.get("block_id") == "__EOF__":
                await self._flush_all()
                await bus.publish("sessions", {"block_id": "__EOF__"})
                self.still_open = len([b for b, buf in self._buffers.items() if buf])
                print(
                    f"[Sessionizer] Done. "
                    f"Events={self.events_received:,} | "
                    f"Sessions={self.sessions_closed:,} | "
                    f"Unique blocks={self.unique_blocks:,}"
                )
                break

            block_id = event["block_id"]
            event_id = event.get("event_id", "UNK")

            # Track unique blocks
            if block_id not in self._buffers:
                self.unique_blocks += 1

            self._buffers[block_id].append(event_id)
            self.events_received += 1

            # Publish a session when buffer hits window_size
            if len(self._buffers[block_id]) >= self.window_size:
                await self._publish_session(block_id)

    async def _publish_session(self, block_id: str) -> None:
        sequence = list(self._buffers[block_id])
        self._buffers[block_id].clear()
        self._window_counts[block_id] += 1

        await bus.publish("sessions", {
            "block_id": block_id,
            "sequence": sequence,
            "window":   self._window_counts[block_id],
            "size":     len(sequence),
        })
        self.sessions_closed += 1

    async def _flush_all(self) -> None:
        """Publish any partial buffers remaining when EOF arrives."""
        for block_id, buffer in self._buffers.items():
            if len(buffer) >= 2:   # need at least 2 events to score
                await self._publish_session(block_id)

    def stats(self) -> dict:
        return {
            "events_received": self.events_received,
            "sessions_closed": self.sessions_closed,
            "unique_blocks":   self.unique_blocks,
            "still_open":      self.still_open,
        }