"""
lstm_model.py
-------------
LSTM-based anomaly detector for HDFS event sequences.

Replaces the bigram TransitionModel in anomaly_agent.py.
Everything else in the pipeline stays identical.

Architecture
------------
- Embedding layer: maps each event ID (E1...E29) to a dense vector
- LSTM layer: reads the sequence and maintains hidden state (the "memory")
- Linear layer: projects hidden state to next-event probabilities
- Training objective: predict the next event given all previous events
  (this is called a language model objective)
- Anomaly score: mean negative log-probability of each event given its history
  Lower score = more anomalous (same convention as the Markov model)

Why this gives you "memory"
---------------------------
The LSTM hidden state carries information about the entire sequence history,
not just the previous one event. So when scoring event E9 at position 15,
the model considers everything from E1 through E14 — not just E8.

Requirements
------------
    pip install torch --break-system-packages

No GPU needed — this model is small enough to train on CPU in under a minute.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# -------------------------
# Vocabulary
# -------------------------
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "UNK"


class EventVocab:
    """Maps event ID strings to integer indices and back."""

    def __init__(self):
        self.token2idx: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2token: dict[int, str] = {0: PAD_TOKEN, 1: UNK_TOKEN}

    def fit(self, sequences: list[list[str]]) -> None:
        for seq in sequences:
            for token in seq:
                if token not in self.token2idx:
                    idx = len(self.token2idx)
                    self.token2idx[token] = idx
                    self.idx2token[idx] = token

    def encode(self, sequence: list[str]) -> list[int]:
        return [self.token2idx.get(t, self.token2idx[UNK_TOKEN]) for t in sequence]

    def __len__(self) -> int:
        return len(self.token2idx)


# -------------------------
# Dataset
# -------------------------
class SequenceDataset(Dataset):
    """
    For each sequence [E1, E2, E5, E9, E3]:
    Creates (input, target) pairs where:
      input  = [E1, E2, E5, E9]   (all but last)
      target = [E2, E5, E9, E3]   (all but first)
    The LSTM learns to predict the next event at every position.
    """

    def __init__(self, sequences: list[list[int]], min_len: int = 3):
        self.pairs = []
        for seq in sequences:
            if len(seq) >= min_len:
                self.pairs.append((seq[:-1], seq[1:]))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def collate_fn(batch):
    """Pad sequences in a batch to the same length."""
    inputs, targets = zip(*batch)
    max_len = max(len(s) for s in inputs)

    def pad(seqs):
        return torch.tensor(
            [s + [0] * (max_len - len(s)) for s in seqs],
            dtype=torch.long
        )

    return pad(inputs), pad(targets)


# -------------------------
# LSTM Model
# -------------------------
class LSTMAnomalyModel(nn.Module):
    """
    LSTM language model for event sequences.

    embed_dim  : size of event embedding vectors
    hidden_dim : size of LSTM hidden state (the "memory")
    num_layers : number of stacked LSTM layers
    vocab_size : number of unique event types
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim:  int = 32,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout:    float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len) integer token indices
        returns: (batch, seq_len, vocab_size) logits
        """
        embedded = self.embedding(x)          # (batch, seq_len, embed_dim)
        out, _   = self.lstm(embedded)        # (batch, seq_len, hidden_dim)
        logits   = self.fc(out)               # (batch, seq_len, vocab_size)
        return logits


# -------------------------
# Trainer wrapper
# -------------------------
class LSTMModel:
    """
    Drop-in replacement for TransitionModel.
    Same interface: fit(), score(), calibrate(), top_bad_transitions()
    """

    def __init__(
        self,
        embed_dim:  int   = 32,
        hidden_dim: int   = 64,
        num_layers: int   = 2,
        epochs:     int   = 10,
        batch_size: int   = 128,
        lr:         float = 1e-3,
        smoothing:  float = 1e-6,
    ):
        self.embed_dim  = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs     = epochs
        self.batch_size = batch_size
        self.lr         = lr
        self.smoothing  = smoothing

        self.vocab:     EventVocab        = EventVocab()
        self.model:     LSTMAnomalyModel  = None
        self.threshold: float             = -999.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, sequences: list[list[str]]) -> None:
        print(f"[LSTMModel] Building vocabulary...")
        self.vocab.fit(sequences)
        vocab_size = len(self.vocab)
        print(f"[LSTMModel] Vocabulary size: {vocab_size} tokens")

        # Encode sequences
        encoded = [self.vocab.encode(seq) for seq in sequences]

        # Build dataset and dataloader
        dataset    = SequenceDataset(encoded)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )

        # Build model
        self.model = LSTMAnomalyModel(
            vocab_size=vocab_size,
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD

        print(f"[LSTMModel] Training on {self.device} for {self.epochs} epochs...")
        self.model.train()

        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            batches    = 0
            for inputs, targets in dataloader:
                inputs  = inputs.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                logits = self.model(inputs)          # (batch, seq, vocab)

                # Reshape for cross entropy: (batch*seq, vocab) vs (batch*seq,)
                loss = criterion(
                    logits.view(-1, vocab_size),
                    targets.view(-1),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                batches    += 1

            avg_loss = total_loss / batches if batches else 0
            print(f"[LSTMModel] Epoch {epoch}/{self.epochs} — loss: {avg_loss:.4f}")

        self.model.eval()
        print("[LSTMModel] Training complete.")

    def score(self, sequence: list[str]) -> float:
        """
        Score a sequence using mean negative log-probability.
        Lower = more anomalous. Same convention as TransitionModel.
        """
        if self.model is None or len(sequence) < 2:
            return 0.0

        encoded = self.vocab.encode(sequence)
        inputs  = torch.tensor([encoded[:-1]], dtype=torch.long).to(self.device)
        targets = encoded[1:]

        with torch.no_grad():
            logits = self.model(inputs)           # (1, seq_len, vocab_size)
            probs  = torch.softmax(logits[0], dim=-1)  # (seq_len, vocab_size)

        log_prob = 0.0
        for i, target_idx in enumerate(targets):
            p = probs[i, target_idx].item()
            p = max(p, self.smoothing)            # floor to avoid log(0)
            log_prob += math.log(p)

        # Normalise by sequence length so long/short sequences are comparable
        return log_prob / len(targets)

    def calibrate(self, normal_sequences: list[list[str]], percentile: int) -> float:
        """Score all normal sequences and set threshold at given percentile."""
        scores = [self.score(seq) for seq in normal_sequences if len(seq) >= 2]
        self.threshold = float(np.percentile(scores, percentile))
        return self.threshold

    def top_bad_transitions(self, sequence: list[str], n: int = 3) -> list[dict]:
        """
        Return the n positions in the sequence where the model was
        most surprised — i.e. assigned lowest probability to the actual event.
        """
        if self.model is None or len(sequence) < 2:
            return []

        encoded = self.vocab.encode(sequence)
        inputs  = torch.tensor([encoded[:-1]], dtype=torch.long).to(self.device)
        targets = encoded[1:]

        with torch.no_grad():
            logits = self.model(inputs)
            probs  = torch.softmax(logits[0], dim=-1)

        pairs = []
        for i, target_idx in enumerate(targets):
            p    = probs[i, target_idx].item()
            src  = sequence[i]
            dst  = sequence[i + 1]
            pairs.append({
                "from":  src,
                "to":    dst,
                "prob":  round(p, 8),
                "log_p": round(math.log(max(p, self.smoothing)), 4),
            })

        pairs.sort(key=lambda x: x["prob"])
        return pairs[:n]

    def save(self, path: Path) -> None:
        """Save model and vocab to disk so you don't retrain every run."""
        torch.save({
            "model_state": self.model.state_dict(),
            "vocab":       self.vocab,
            "threshold":   self.threshold,
            "config": {
                "embed_dim":  self.embed_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "vocab_size": len(self.vocab),
            }
        }, path)
        print(f"[LSTMModel] Saved to {path}")

    def load(self, path: Path) -> None:
        """Load a previously saved model — skip retraining."""
        checkpoint = torch.load(path, map_location=self.device)
        self.vocab     = checkpoint["vocab"]
        self.threshold = checkpoint["threshold"]
        cfg            = checkpoint["config"]

        self.model = LSTMAnomalyModel(
            vocab_size=cfg["vocab_size"],
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        print(f"[LSTMModel] Loaded from {path}")
