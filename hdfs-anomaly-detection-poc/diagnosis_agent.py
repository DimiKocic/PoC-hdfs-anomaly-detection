"""
diagnosis_agent.py
------------------
Phase 4 — Diagnosis Agent

Subscribes to "detections" topic.
For each detection, analyses the event sequence and bad transitions
to classify what type of failure is occurring.

Classification is based on sequential pattern matching —
the same way a senior engineer would read the logs.
Each failure type has a set of defining event patterns.
The agent scores each category and picks the best match.

Published message on topic "diagnoses":
{
    "block_id":       str,
    "failure_type":   str,    # e.g. "replication_failure"
    "confidence":     float,  # 0.0 to 1.0
    "evidence":       list,   # which patterns matched
    "score":          float,  # anomaly score from detector
    "sequence":       list,   # full event sequence
    "recommendation": str     # plain English explanation
}
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from message_bus import bus


# -------------------------
# Failure type definitions
# -------------------------
# Each failure type has:
#   - patterns : list of event subsequences that indicate this failure
#                each pattern is a list of events that must appear
#                consecutively or within proximity in the sequence
#   - keywords : individual events that strongly indicate this type
#   - weight   : how strongly each match contributes to the score
#   - recommendation: what the planner should do

FAILURE_TYPES = {
    "replication_failure": {
        "patterns":        [["E11", "E11"], ["E9", "E11"], ["E11", "E9", "E11"]],
        "keywords":        ["E11", "E29"],
        "recommendation":  "Block replication has failed. Restart the block and trigger re-replication to healthy nodes.",
    },
    "write_failure": {
        "patterns":        [["E7", "E12"], ["E12", "E11"], ["E7", "E11"]],
        "keywords":        ["E7", "E12"],
        "recommendation":  "Write operation failed mid-transfer. Restart the block write pipeline.",
    },
    "network_failure": {
        "patterns":        [["E14", "E11"], ["E10", "E11"], ["E9", "E9"]],
        "keywords":        ["E14", "E10"],
        "recommendation":  "Network communication failure detected. Check node connectivity and restart affected block.",
    },
    "replication_timeout": {
        "patterns":        [["E29"]],
        "keywords":        ["E29"],
        "recommendation":  "Replication monitor timed out. Block is under-replicated. Force re-replication.",
    },
    "data_transfer_failure": {
        "patterns":        [["E5", "E11"], ["E6", "E11"], ["E9", "E11", "E11"]],
        "keywords":        ["E4", "E17"],
        "recommendation":  "Data transfer interrupted. Restart the block transfer from source.",
    },
    "unknown_failure": {
        "patterns":        [],
        "keywords":        [],
        "recommendation":  "Unclassified anomaly. Escalate to human operator for investigation.",
    },
}


def _contains_pattern(sequence: list[str], pattern: list[str]) -> bool:
    """
    Check if a pattern (subsequence) appears anywhere in the sequence.
    Events in the pattern must appear in order but do not need to be
    strictly consecutive — they can have other events between them.
    This mirrors how an engineer would look for a pattern across a log.
    """
    pat_idx = 0
    for event in sequence:
        if event == pattern[pat_idx]:
            pat_idx += 1
            if pat_idx == len(pattern):
                return True
    return False


def _contains_consecutive(sequence: list[str], pattern: list[str]) -> bool:
    """
    Check if a pattern appears as consecutive events in the sequence.
    Stricter than _contains_pattern — used for tight failure signatures.
    """
    n, m = len(sequence), len(pattern)
    for i in range(n - m + 1):
        if sequence[i:i + m] == pattern:
            return True
    return False


def diagnose(sequence: list[str], bad_transitions: list[dict]) -> dict:
    """
    Score each failure type against the sequence and return the best match.

    Scoring:
    - Each matching subsequence pattern adds 2 points
    - Each matching consecutive pattern adds 3 points (stronger signal)
    - Each keyword event present in sequence adds 1 point
    - Bad transitions involving the type's keywords add 0.5 points each
    """
    bad_events = set()
    for t in bad_transitions:
        bad_events.add(t["from"])
        bad_events.add(t["to"])

    scores     = {}
    evidence   = {}

    for failure_type, definition in FAILURE_TYPES.items():
        if failure_type == "unknown_failure":
            continue

        score    = 0.0
        matched  = []

        # Check subsequence patterns
        for pattern in definition["patterns"]:
            if _contains_consecutive(sequence, pattern):
                score += 3.0
                matched.append(f"consecutive pattern {pattern}")
            elif _contains_pattern(sequence, pattern):
                score += 2.0
                matched.append(f"subsequence pattern {pattern}")

        # Check keyword events
        for keyword in definition["keywords"]:
            if keyword in sequence:
                score += 1.0
                matched.append(f"keyword {keyword} present")

        # Boost if bad transitions involve this type's keywords
        for keyword in definition["keywords"]:
            if keyword in bad_events:
                score += 0.5
                matched.append(f"keyword {keyword} in bad transitions")

        scores[failure_type]  = score
        evidence[failure_type] = matched

    # Pick best scoring type
    best_type  = max(scores, key=scores.get)
    best_score = scores[best_type]

    # If nothing matched, classify as unknown
    if best_score == 0:
        best_type = "unknown_failure"
        matched   = ["no known patterns matched"]
    else:
        matched = evidence[best_type]

    # Confidence: normalize best score against max possible
    max_possible = 10.0
    confidence   = min(best_score / max_possible, 1.0)

    return {
        "failure_type":   best_type,
        "confidence":     round(confidence, 3),
        "evidence":       matched,
        "recommendation": FAILURE_TYPES[best_type]["recommendation"],
        "all_scores":     {k: round(v, 2) for k, v in scores.items()},
    }


class DiagnosisAgent:
    """
    Subscribes to "detections".
    Classifies each detection into a failure type.
    Publishes diagnosis to "diagnoses".
    """

    def __init__(self):
        self.diagnoses_made   = 0
        self.type_counts: dict[str, int] = {}

    async def run(self) -> None:
        queue = bus.subscribe("detections")
        print("[DiagnosisAgent] Listening for detections...")

        while True:
            detection = await queue.get()

            if detection.get("block_id") == "__EOF__":
                await bus.publish("diagnoses", {"block_id": "__EOF__"})
                print(
                    f"[DiagnosisAgent] Done. "
                    f"Diagnoses made={self.diagnoses_made:,} | "
                    f"Types={self.type_counts}"
                )
                break

            block_id       = detection["block_id"]
            sequence       = detection["sequence"]
            bad_transitions = detection.get("top_bad_transitions", [])
            score          = detection["score"]

            # Run diagnosis
            result = diagnose(sequence, bad_transitions)

            self.diagnoses_made += 1
            self.type_counts[result["failure_type"]] = (
                self.type_counts.get(result["failure_type"], 0) + 1
            )

            # Print to terminal
            print(
                f"[DiagnosisAgent] {block_id[:30]:<30} "
                f"→ {result['failure_type']:<25} "
                f"confidence={result['confidence']:.2f}"
            )

            # Publish diagnosis
            await bus.publish("diagnoses", {
                "block_id":       block_id,
                "failure_type":   result["failure_type"],
                "confidence":     result["confidence"],
                "evidence":       result["evidence"],
                "recommendation": result["recommendation"],
                "score":          score,
                "sequence":       sequence,
                "all_scores":     result["all_scores"],
            })

    def stats(self) -> dict:
        return {
            "diagnoses_made": self.diagnoses_made,
            "type_breakdown": self.type_counts,
        }