# HDFS Anomaly Detection — Multi-Agent PoC

A proof-of-concept for real-time failure detection on HDFS log streams using a
multi-agent pipeline with an **LSTM-based** anomaly detector. This PoC accompanies
a BS thesis at Deree ACG on *Multi-Agent Log Stream Analysis for Real-Time Failure
Detection and Autonomous Response*. The full thesis explores Transformer encoding
and Autoencoder compression in addition to LSTM; this PoC focuses on the LSTM
temporal-modelling component end-to-end.

## Pipeline

```
HDFS.log
   │
   ▼
┌──────────────┐    raw_events    ┌──────────────┐    sessions    ┌───────────────┐
│  Replayer    │ ───────────────▶ │ Sessionizer  │ ─────────────▶ │ AnomalyAgent  │
└──────────────┘                  └──────────────┘                │   (LSTM)      │
                                                                  └──────┬────────┘
                                                                         │ detections
                                                                         ▼
                                                                  ┌───────────────┐
                                                                  │ DiagnosisAgent│
                                                                  └──────┬────────┘
                                                                         │ diagnoses
                                                                         ▼
                                                                  ┌───────────────┐
                                                                  │ PlannerAgent  │
                                                                  └──────┬────────┘
                                                                         │ actions
                                                                         ▼
                                                                    ActionConsumer
```

All components communicate over an async pub/sub message bus.

## Files

| File | Role |
|---|---|
| `main.py` | Entry point. Wires everything together. |
| `message_bus.py` | Async pub/sub backbone. |
| `event_replayer.py` | Reads `HDFS.log`, parses lines, publishes structured events at a controlled speed. |
| `sessionizer.py` | Groups events by `BlockId` into sliding windows. |
| `anomaly_agent.py` | Scores each session using the LSTM model. |
| `lstm_model.py` | LSTM language-model architecture and training loop. |
| `lstm_model.pt` | Pretrained weights (ships with the repo so you can skip training). |
| `diagnosis_agent.py` | Classifies the type of failure behind a detection. |
| `planner_agent.py` | Decides on an action (restart vs. escalate) given a diagnosis. |
| `threshold.py` | Threshold-tuning utility that produces `docs/threshold_curve.png`. |
| `inspectScript.py` | Quick sanity-check / inspection helper. |
| `docs/threshold_curve.png` | F1 / precision / recall vs. threshold. |

## Setup

```bash
git clone <this-repo>
cd hdfs-anomaly-detection-poc

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

The HDFS_v1 dataset is **not included** in the repo (~1.8 GB). Grab it from
[LogHub](https://github.com/logpai/loghub) — you need:

```
HDFS_v1/
├── HDFS.log
└── preprocessed/
    ├── HDFS.log_templates.csv
    ├── Event_traces.csv
    └── anomaly_label.csv
```

Then either drop the `HDFS_v1/` folder next to `main.py`, or point at it via env var:

```bash
export HDFS_DATA_DIR=/path/to/your/HDFS_v1
```

## Running

```bash
python main.py
```

Expected output (truncated):

```
======================================================================
  HDFS Anomaly Detection PoC - Phase 5: Planner Agent
======================================================================
[Replayer] Starting — file: HDFS.log
[Replayer] Speed: 500 events/sec | Max events: 5000

  BLOCK_ID                            ACTION           FAILURE TYPE               CONF
  ------------------------------------------------------------------------------------------
  🔄 blk_-1608999687919862906          restart_block    transient_io_error         0.91
  🚨 blk_38865049064139660             escalate         data_corruption            0.97
  ...
```

## Tuning

Edit the config block at the top of `main.py`:

```python
REPLAY_SPEED   = 500    # events/sec (50 = readable, 5000 = fast burn)
MAX_EVENTS     = 5000   # set to None to replay the full ~11M-line file
SESSION_WINDOW = 20     # sliding window size for the sessionizer
```

## Message bus topics

| Topic | Published by | Consumed by |
|---|---|---|
| `raw_events` | EventReplayer | Sessionizer |
| `sessions` | Sessionizer | AnomalyAgent |
| `detections` | AnomalyAgent | DiagnosisAgent |
| `diagnoses` | DiagnosisAgent | PlannerAgent |
| `actions` | PlannerAgent | ActionConsumer |

## Status

This is a research PoC, not production code. The LSTM weights bundled here
are trained on a subset of HDFS_v1 — retrain on your own slice via
`lstm_model.py` if you want different behaviour.

## License

MIT — see `LICENSE`.
