"""
message_bus.py
--------------
In-memory async pub/sub message bus.

Every component in the PoC talks ONLY through this bus.
No component calls another directly — they publish events
and subscribe to topics. This keeps everything decoupled.

Topics used in this PoC:
  "raw_events"   — individual log lines parsed into dicts (from Replayer)
  "sessions"     — completed block sessions (from Sessionizer)
  "detections"   — anomaly flags (from Anomaly Agent)
  "diagnoses"    — failure type classifications (from Diagnosis Agent)
  "actions"      — planned actions (from Planner Agent)
  "outcomes"     — simulator results (from Digital Twin)
  "metrics"      — metric updates (from Metrics Collector)
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any


class MessageBus:
    """
    Simple async pub/sub bus backed by asyncio.Queue per subscriber.

    Usage:
        bus = MessageBus()

        # subscriber side
        queue = bus.subscribe("raw_events")
        async for msg in queue:
            ...

        # publisher side
        await bus.publish("raw_events", {"block_id": "blk_123", ...})
    """

    def __init__(self):
        # topic -> list of queues (one per subscriber)
        self._subscribers: dict[str, list[asyncio.Queue]] = defaultdict(list)
        # audit log: every message ever published, in order
        self._audit_log: list[dict[str, Any]] = []

    def subscribe(self, topic: str, maxsize: int = 0) -> asyncio.Queue:
        """
        Register a new subscriber for a topic.
        Returns a Queue the subscriber reads from.
        maxsize=0 means unlimited buffer.
        """
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers[topic].append(q)
        return q

    async def publish(self, topic: str, message: dict[str, Any]) -> None:
        """
        Publish a message to all subscribers of a topic.
        The message is shallow-copied so subscribers can't mutate each other's view.
        """
        msg = {"topic": topic, **message}
        self._audit_log.append(msg)

        for q in self._subscribers.get(topic, []):
            await q.put(dict(msg))  # each subscriber gets its own copy

    def get_audit_log(self) -> list[dict[str, Any]]:
        """Return a snapshot of everything published so far."""
        return list(self._audit_log)

    def topic_stats(self) -> dict[str, int]:
        """How many messages are currently sitting unread per topic."""
        return {
            topic: sum(q.qsize() for q in queues)
            for topic, queues in self._subscribers.items()
        }


# Singleton — everyone imports this and uses the same bus instance
bus = MessageBus()
