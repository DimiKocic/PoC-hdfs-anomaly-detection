"""
main.py
-------
Entry point. Wires the full agent pipeline together.

Data flow:
  HDFS.log
    -> Replayer       -> "raw_events"
    -> Sessionizer    -> "sessions"
    -> AnomalyAgent   -> "detections"
    -> DiagnosisAgent -> "diagnoses"
    -> PlannerAgent   -> "actions"
    -> Terminal consumer
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from message_bus import bus
from event_replayer import EventReplayer
from sessionizer import Sessionizer
from anomaly_agent import AnomalyAgent
from diagnosis_agent import DiagnosisAgent
from planner_agent import PlannerAgent

# -------------------------
# CONFIG
# -------------------------
# Point HDFS_DATA_DIR at your local copy of the HDFS_v1 dataset.
# Defaults to ./HDFS_v1 (relative to this file) if not set.
BASE = Path(os.environ.get("HDFS_DATA_DIR", Path(__file__).parent / "HDFS_v1"))

HDFS_LOG_PATH  = BASE / "HDFS.log"
TEMPLATES_PATH = BASE / "preprocessed" / "HDFS.log_templates.csv"
TRACES_PATH    = BASE / "preprocessed" / "Event_traces.csv"
LABELS_PATH    = BASE / "preprocessed" / "anomaly_label.csv"

REPLAY_SPEED   = 500
MAX_EVENTS     = 5000
SESSION_WINDOW = 20


async def action_consumer(queue: asyncio.Queue) -> None:
    """Prints planned actions to terminal."""
    print("\n[ActionConsumer] Waiting for planned actions...\n")
    print(f"  {'BLOCK_ID':<35} {'ACTION':<16} {'FAILURE TYPE':<26} {'CONF':>5}")
    print("  " + "-" * 90)

    restarts    = 0
    escalations = 0

    while True:
        msg = await queue.get()
        if msg.get("block_id") == "__EOF__":
            print(f"\n[ActionConsumer] Done. Restarts={restarts} | Escalations={escalations}")
            break

        action = msg["action"]
        icon   = "🔄" if action == "restart_block" else "🚨"

        if action == "restart_block":
            restarts += 1
        else:
            escalations += 1

        print(
            f"  {icon} {msg['block_id']:<33} "
            f"{action:<16} "
            f"{msg['failure_type']:<26} "
            f"{msg['confidence']:>5.2f}"
        )


async def main():
    print("=" * 70)
    print("  HDFS Anomaly Detection PoC - Phase 5: Planner Agent")
    print("=" * 70)

    for p in [HDFS_LOG_PATH, TEMPLATES_PATH, TRACES_PATH]:
        if not p.exists():
            print(f"\n[ERROR] File not found: {p}")
            print("        Set HDFS_DATA_DIR to point at your HDFS_v1 dataset folder,")
            print("        or place the dataset at ./HDFS_v1/ next to main.py.")
            return

    # Train anomaly agent
    agent = AnomalyAgent(traces_path=TRACES_PATH, labels_path=LABELS_PATH)
    agent.train()

    # Subscribe BEFORE anything publishes
    action_queue = bus.subscribe("actions")

    replayer        = EventReplayer(HDFS_LOG_PATH, templates_path=TEMPLATES_PATH, speed=REPLAY_SPEED, max_events=MAX_EVENTS)
    sessionizer     = Sessionizer(window_size=SESSION_WINDOW)
    diagnosis_agent = DiagnosisAgent()
    planner_agent   = PlannerAgent()

    await asyncio.gather(
        replayer.run(),
        sessionizer.run(),
        agent.run(),
        diagnosis_agent.run(),
        planner_agent.run(),
        action_consumer(action_queue),
    )

    print("\n=== Final Stats ===")
    print(f"Replayer        : {replayer.stats()}")
    print(f"Sessionizer     : {sessionizer.stats()}")
    print(f"AnomalyAgent    : {agent.stats()}")
    print(f"DiagnosisAgent  : {diagnosis_agent.stats()}")
    print(f"PlannerAgent    : {planner_agent.stats()}")


if __name__ == "__main__":
    asyncio.run(main())
