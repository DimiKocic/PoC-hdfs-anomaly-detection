"""
calibrate_threshold.py
----------------------
One-time threshold calibration script.

Scores every block in Event_traces.csv using the trained LSTM,
compares against ground truth labels (Success/Fail),
and finds the threshold that maximizes F1 score.

Run once:
    python calibrate_threshold.py

Then copy the printed threshold into anomaly_agent.py as FIXED_THRESHOLD.

Output:
  - Precision/Recall/F1 at every threshold
  - Best threshold value
  - A simple plot saved as threshold_curve.png
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lstm_model import LSTMModel

# -------------------------
# CONFIG
# -------------------------
BASE         = Path("/Users/Dimitrije/Downloads/HDFS_v1")
TRACES_PATH  = BASE / "preprocessed" / "Event_traces.csv"
MODEL_CACHE  = Path("lstm_model.pt")
MIN_SEQ_LEN  = 10
OUTPUT_PLOT  = Path("threshold_curve.png")


def parse_feature_sequence(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.startswith("["):
        inner = raw[1:-1]
        return [tok.strip() for tok in inner.split(",") if tok.strip()]
    return raw.split()


def precision_recall_f1(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def main():
    # 1) Load model
    if not MODEL_CACHE.exists():
        print(f"[ERROR] No cached model found at {MODEL_CACHE}")
        print("Run main.py first to train and save the LSTM.")
        return

    print("[Calibrator] Loading LSTM model...")
    model = LSTMModel()
    model.load(MODEL_CACHE)

    # 2) Load all blocks with labels
    print("[Calibrator] Loading Event_traces.csv...")
    df = pd.read_csv(TRACES_PATH)
    print(f"[Calibrator] Total blocks: {len(df):,}")
    print(f"[Calibrator] Anomalous (Fail): {(df['Label'] == 'Fail').sum():,}")
    print(f"[Calibrator] Normal (Success): {(df['Label'] == 'Success').sum():,}")

    # 3) Score every block
    print("[Calibrator] Scoring all blocks...")
    scores = []
    labels = []
    skipped = 0

    for _, row in df.iterrows():
        seq = parse_feature_sequence(str(row["Features"]))
        if len(seq) < MIN_SEQ_LEN:
            skipped += 1
            continue

        score = model.score(seq)
        label = 1 if row["Label"] == "Fail" else 0

        scores.append(score)
        labels.append(label)

    print(f"[Calibrator] Scored: {len(scores):,} | Skipped (too short): {skipped:,}")

    scores = np.array(scores)
    labels = np.array(labels)

    # 4) Try every percentile from 1 to 30 as threshold
    print("[Calibrator] Searching for best threshold...")
    results = []

    thresholds = np.percentile(scores, np.arange(1, 31))

    for pct, threshold in zip(range(1, 31), thresholds):
        predictions = (scores < threshold).astype(int)
        p, r, f1 = precision_recall_f1(labels, predictions)
        detection_rate = predictions.mean() * 100
        results.append({
            "percentile":     pct,
            "threshold":      round(threshold, 4),
            "precision":      round(p, 4),
            "recall":         round(r, 4),
            "f1":             round(f1, 4),
            "detection_rate": round(detection_rate, 2),
        })

    # 5) Print results table
    print(f"\n{'PCT':>4}  {'THRESHOLD':>10}  {'PRECISION':>10}  {'RECALL':>8}  {'F1':>8}  {'DET%':>6}")
    print("-" * 60)
    best = max(results, key=lambda x: x["f1"])
    for r in results:
        marker = " <-- BEST" if r["percentile"] == best["percentile"] else ""
        print(
            f"{r['percentile']:>4}  {r['threshold']:>10.4f}  "
            f"{r['precision']:>10.4f}  {r['recall']:>8.4f}  "
            f"{r['f1']:>8.4f}  {r['detection_rate']:>5.1f}%{marker}"
        )

    print(f"\n[Calibrator] Best threshold : {best['threshold']}")
    print(f"[Calibrator] At percentile  : {best['percentile']}")
    print(f"[Calibrator] F1 score       : {best['f1']}")
    print(f"[Calibrator] Precision      : {best['precision']}")
    print(f"[Calibrator] Recall         : {best['recall']}")
    print(f"[Calibrator] Detection rate : {best['detection_rate']}%")

    print(f"\n[Calibrator] Copy this into anomaly_agent.py:")
    print(f"  FIXED_THRESHOLD = {best['threshold']}")

    # 6) Plot precision, recall, F1 vs percentile
    pcts   = [r["percentile"]  for r in results]
    precs  = [r["precision"]   for r in results]
    recs   = [r["recall"]      for r in results]
    f1s    = [r["f1"]          for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(pcts, precs, label="Precision", marker="o")
    plt.plot(pcts, recs,  label="Recall",    marker="s")
    plt.plot(pcts, f1s,   label="F1",        marker="^", linewidth=2)
    plt.axvline(x=best["percentile"], color="red", linestyle="--", label=f"Best (pct={best['percentile']})")
    plt.xlabel("Percentile threshold")
    plt.ylabel("Score")
    plt.title("Precision / Recall / F1 vs Threshold Percentile")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT)
    print(f"\n[Calibrator] Plot saved to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()