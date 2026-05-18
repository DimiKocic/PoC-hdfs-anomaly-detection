"""
anomaly_agent.py
----------------
Phase 3 — Anomaly Agent

Supports two models:
  - "markov" : bigram transition probability model (fast, interpretable)
  - "lstm"   : LSTM sequence model (slower to train, better memory)

Switch by setting MODEL_TYPE below.
Everything else — bus subscription, scoring loop, detection publishing — is identical.
"""

from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd
import numpy as np

from message_bus import bus

# -------------------------
# CONFIG — switch model here
# -------------------------
MODEL_TYPE      = "lstm"     # "markov" or "lstm"
SMOOTHING       = 1e-6
MIN_SEQ_LEN     = 10         # skip sessions shorter than this
MODEL_CACHE     = Path("lstm_model.pt")
FIXED_THRESHOLD = -0.6738    # calibrated by calibrate_threshold.py — DO NOT change manually


def parse_feature_sequence(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.startswith("["):
        inner = raw[1:-1]
        return [tok.strip() for tok in inner.split(",") if tok.strip()]
    return raw.split()


# -------------------------
# Markov model (original)
# -------------------------
class TransitionModel:
    def __init__(self, smoothing: float = SMOOTHING):
        self.smoothing = smoothing
        self.counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.probs:  dict[str, dict[str, float]] = {}
        self.vocab:  set[str] = set()
        self.threshold: float = FIXED_THRESHOLD

    def fit(self, sequences: list[list[str]]) -> None:
        for seq in sequences:
            self.vocab.update(seq)
            for i in range(len(seq) - 1):
                src, dst = seq[i], seq[i + 1]
                self.counts[src][dst] += 1
        for src, dst_counts in self.counts.items():
            total = sum(dst_counts.values())
            self.probs[src] = {dst: count / total for dst, count in dst_counts.items()}

    def score(self, sequence: list[str]) -> float:
        if len(sequence) < 2:
            return 0.0
        log_prob = 0.0
        for i in range(len(sequence) - 1):
            src, dst = sequence[i], sequence[i + 1]
            p = self.probs.get(src, {}).get(dst, self.smoothing)
            log_prob += math.log(p)
        return log_prob / (len(sequence) - 1)

    def top_bad_transitions(self, sequence: list[str], n: int = 3) -> list[dict]:
        pairs = []
        for i in range(len(sequence) - 1):
            src, dst = sequence[i], sequence[i + 1]
            p = self.probs.get(src, {}).get(dst, self.smoothing)
            pairs.append({"from": src, "to": dst, "prob": round(p, 8), "log_p": round(math.log(p), 4)})
        pairs.sort(key=lambda x: x["prob"])
        return pairs[:n]


# -------------------------
# Anomaly Agent
# -------------------------
class AnomalyAgent:

    def __init__(
        self,
        traces_path:  Path,
        labels_path:  Path,
        model_type:   str  = MODEL_TYPE,
        model_cache:  Path = MODEL_CACHE,
    ):
        self.traces_path  = traces_path
        self.labels_path  = labels_path
        self.model_type   = model_type
        self.model_cache  = model_cache

        self.sessions_scored  = 0
        self.anomalies_found  = 0
        self.sessions_skipped = 0
        self.model            = None

    def train(self) -> None:
        print(f"[AnomalyAgent] Model type: {self.model_type.upper()}")
        print("[AnomalyAgent] Loading training data...")

        df        = pd.read_csv(self.traces_path)
        normal_df = df[df["Label"] == "Success"]
        print(f"[AnomalyAgent] Normal (Success) blocks: {len(normal_df):,}")

        normal_sequences = []
        for raw in normal_df["Features"]:
            seq = parse_feature_sequence(str(raw))
            if len(seq) >= 2:
                normal_sequences.append(seq)

        print(f"[AnomalyAgent] Usable sequences: {len(normal_sequences):,}")

        if self.model_type == "lstm":
            from lstm_model import LSTMModel
            self.model = LSTMModel(
                embed_dim=32,
                hidden_dim=64,
                num_layers=2,
                epochs=10,
                batch_size=128,
                lr=1e-3,
            )
            if self.model_cache.exists():
                print(f"[AnomalyAgent] Loading cached LSTM from {self.model_cache}")
                self.model.load(self.model_cache)
            else:
                self.model.fit(normal_sequences)
                self.model.save(self.model_cache)

        else:
            self.model = TransitionModel()
            self.model.fit(normal_sequences)

        # ← KEY CHANGE: always use the calibrated fixed threshold
        self.model.threshold = FIXED_THRESHOLD
        print(f"[AnomalyAgent] Using calibrated threshold: {FIXED_THRESHOLD}")
        print(f"[AnomalyAgent] Min session length to score: {MIN_SEQ_LEN} events")
        print("[AnomalyAgent] Ready.\n")

    async def run(self) -> None:
        queue = bus.subscribe("sessions")
        print("[AnomalyAgent] Listening for sessions...")

        while True:
            session = await queue.get()

            if session.get("block_id") == "__EOF__":
                await bus.publish("detections", {"block_id": "__EOF__"})
                print(
                    f"[AnomalyAgent] Done. "
                    f"Scored={self.sessions_scored:,} | "
                    f"Skipped={self.sessions_skipped:,} | "
                    f"Anomalies={self.anomalies_found:,}"
                )
                break

            block_id = session["block_id"]
            sequence = session["sequence"]
            k        = len(sequence)

            # Skip sessions too short to score meaningfully
            if k < MIN_SEQ_LEN:
                self.sessions_skipped += 1
                continue

            score = self.model.score(sequence)

            # ← KEY CHANGE: use FIXED_THRESHOLD directly, not self.model.threshold
            is_anomaly = score < FIXED_THRESHOLD

            self.sessions_scored += 1
            if is_anomaly:
                self.anomalies_found += 1

            await bus.publish("scores", {
                "block_id":   block_id,
                "k":          k,
                "score":      round(score, 4),
                "threshold":  FIXED_THRESHOLD,
                "is_anomaly": is_anomaly,
            })

            if is_anomaly:
                await bus.publish("detections", {
                    "block_id":            block_id,
                    "k":                   k,
                    "score":               round(score, 4),
                    "threshold":           FIXED_THRESHOLD,
                    "sequence":            sequence,
                    "top_bad_transitions": self.model.top_bad_transitions(sequence),
                })

    def stats(self) -> dict:
        return {
            "model":            self.model_type,
            "threshold":        FIXED_THRESHOLD,
            "sessions_scored":  self.sessions_scored,
            "sessions_skipped": self.sessions_skipped,
            "anomalies_found":  self.anomalies_found,
            "detection_rate":   round(self.anomalies_found / self.sessions_scored * 100, 2)
                                if self.sessions_scored > 0 else 0.0,
        }