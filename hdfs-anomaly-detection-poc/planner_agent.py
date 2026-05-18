"""
planner_agent.py
----------------
Phase 5 — Planner Agent

Subscribes to "diagnoses" topic.
Decides what action to take based on the failure type.
Publishes the planned action to "actions" topic.

Action space (as decided at project start):
  - restart_block : restart the affected block
  - escalate      : hand off to human operator

Decision policy:
  - Any known failure type with confidence >= 0.5 -> restart_block
  - Any known failure type with confidence < 0.5  -> escalate (not confident enough)
  - unknown_failure                               -> escalate

Published message on topic "actions":
{
    "block_id":      str,
    "action":        str,     # "restart_block" or "escalate"
    "reason":        str,     # why this action was chosen
    "failure_type":  str,     # from diagnosis
    "confidence":    float,   # from diagnosis
    "score":         float,   # anomaly score
    "timestamp":     float    # when decision was made
}
"""

from __future__ import annotations

import asyncio
import time

from message_bus import bus

# -------------------------
# Policy config
# -------------------------
CONFIDENCE_THRESHOLD = 0.5   # minimum confidence to act vs escalate

# Which failure types trigger a restart vs escalation
RESTART_TYPES = {
    "replication_failure",
    "write_failure",
    "network_failure",
    "replication_timeout",
    "data_transfer_failure",
}


class PlannerAgent:
    """
    Reads diagnoses and decides what to do.
    Publishes actions to the bus.
    """

    def __init__(self):
        self.actions_taken:   int       = 0
        self.restarts:        int       = 0
        self.escalations:     int       = 0
        self.action_log: list[dict]     = []

    def _decide(self, diagnosis: dict) -> dict:
        """
        Core decision logic.
        Returns action dict with action type and reason.
        """
        failure_type = diagnosis["failure_type"]
        confidence   = diagnosis["confidence"]
        block_id     = diagnosis["block_id"]

        # Unknown failure — always escalate
        if failure_type == "unknown_failure":
            return {
                "action": "escalate",
                "reason": "Failure type could not be classified. Human investigation required.",
            }

        # Known failure but low confidence — escalate to be safe
        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "action": "escalate",
                "reason": f"Failure type '{failure_type}' detected but confidence {confidence:.2f} is below threshold {CONFIDENCE_THRESHOLD}. Escalating to be safe.",
            }

        # Known failure with sufficient confidence — restart
        if failure_type in RESTART_TYPES:
            return {
                "action": "restart_block",
                "reason": f"Confident {failure_type} detected (confidence={confidence:.2f}). Initiating block restart.",
            }

        # Fallback
        return {
            "action": "escalate",
            "reason": f"No restart policy defined for failure type '{failure_type}'.",
        }

    async def run(self) -> None:
        queue = bus.subscribe("diagnoses")
        print("[PlannerAgent] Listening for diagnoses...")

        while True:
            diagnosis = await queue.get()

            if diagnosis.get("block_id") == "__EOF__":
                await bus.publish("actions", {"block_id": "__EOF__"})
                print(
                    f"[PlannerAgent] Done. "
                    f"Actions={self.actions_taken:,} | "
                    f"Restarts={self.restarts:,} | "
                    f"Escalations={self.escalations:,}"
                )
                break

            block_id     = diagnosis["block_id"]
            failure_type = diagnosis["failure_type"]
            confidence   = diagnosis["confidence"]
            score        = diagnosis["score"]

            decision = self._decide(diagnosis)
            action   = decision["action"]
            reason   = decision["reason"]

            self.actions_taken += 1
            if action == "restart_block":
                self.restarts += 1
            else:
                self.escalations += 1

            # Log it
            log_entry = {
                "block_id":     block_id,
                "action":       action,
                "reason":       reason,
                "failure_type": failure_type,
                "confidence":   confidence,
                "score":        score,
                "timestamp":    time.time(),
            }
            self.action_log.append(log_entry)

            # Print to terminal
            icon = "🔄" if action == "restart_block" else "🚨"
            print(
                f"[PlannerAgent] {icon} {block_id[:30]:<30} "
                f"→ {action:<15} | {failure_type} (conf={confidence:.2f})"
            )

            # Publish action
            await bus.publish("actions", log_entry)

    def stats(self) -> dict:
        return {
            "actions_taken": self.actions_taken,
            "restarts":      self.restarts,
            "escalations":   self.escalations,
            "escalation_rate": round(self.escalations / self.actions_taken * 100, 2)
                               if self.actions_taken > 0 else 0.0,
        }