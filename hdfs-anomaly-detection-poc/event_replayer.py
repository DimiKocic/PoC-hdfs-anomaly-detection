"""
event_replayer.py
-----------------
Phase 1 — Event Replayer with live template matching.

Reads HDFS.log line by line at controlled speed.
For each line:
  1. Extracts BlockId using regex
  2. Matches line against Drain templates from HDFS.log_templates.csv
  3. Publishes structured event onto "raw_events" topic

Template format: [*]Receiving block[*]src:[*]dest:[*]
[*] at start/end = zero or more chars (.*) 
[*] in middle    = one or more chars (.+)
"""

from __future__ import annotations

import re
import time
import asyncio
from datetime import datetime
from pathlib import Path

import pandas as pd

from message_bus import bus

BLOCK_RE    = re.compile(r"(blk_-?\d+)")
DATETIME_RE = re.compile(r"^(\d{6})\s+(\d{6})")


def _parse_timestamp(line: str) -> str | None:
    m = DATETIME_RE.match(line)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")
        return dt.isoformat()
    except ValueError:
        return None


def _template_to_regex(template: str) -> re.Pattern:
    """
    Convert Drain template to regex.

    Template: [*]PacketResponder[*]for block[*]terminating[*]

    Rules:
    - Split on [*] to get literal parts
    - Leading [*]  (empty first part)  -> .* (zero or more)
    - Trailing [*] (empty last part)   -> .* (zero or more)  
    - Middle [*]                       -> .+ (one or more, must have something)
    - Each literal part is re.escaped

    This way "terminating[*]" at end doesn't require chars after it.
    """
    parts = template.split("[*]")
    regex_parts = []

    for i, part in enumerate(parts):
        escaped = re.escape(part)
        regex_parts.append(escaped)

        # Add wildcard between parts (not after the last one)
        if i < len(parts) - 1:
            next_part = parts[i + 1]
            # Use .* if either side of the wildcard is empty (start/end)
            # Use .+ if both sides have content (middle wildcard)
            if part == "" or next_part == "":
                regex_parts.append(".*?")
            else:
                regex_parts.append(".+?")

    regex_str = "".join(regex_parts)
    return re.compile(regex_str, re.IGNORECASE | re.DOTALL)


def load_templates(templates_csv: Path) -> list[tuple[str, re.Pattern]]:
    """Load HDFS.log_templates.csv and compile each template into a regex."""
    df = pd.read_csv(templates_csv)

    id_col  = next((c for c in ["EventId",  "event_id",  "Id"]              if c in df.columns), None)
    tpl_col = next((c for c in ["EventTemplate", "Template", "event_template"] if c in df.columns), None)

    if not id_col or not tpl_col:
        raise KeyError(f"Cannot find EventId/EventTemplate columns. Found: {list(df.columns)}")

    patterns = []
    for _, row in df.iterrows():
        event_id = str(row[id_col]).strip()
        template = str(row[tpl_col]).strip()
        pat = _template_to_regex(template)
        patterns.append((event_id, pat))

    print(f"[Replayer] Loaded {len(patterns)} templates from {templates_csv.name}")
    return patterns


def match_event_id(line: str, patterns: list[tuple[str, re.Pattern]]) -> str:
    """Try each template regex. Return first matching EventId or UNK."""
    for event_id, pat in patterns:
        if pat.search(line):
            return event_id
    return "UNK"


class EventReplayer:

    def __init__(
        self,
        log_path: Path,
        templates_path: Path,
        speed: float = 500.0,
        max_events: int | None = None,
    ):
        self.log_path        = log_path
        self.templates_path  = templates_path
        self.speed           = speed
        self.max_events      = max_events
        self._delay          = 1.0 / speed
        self._patterns: list[tuple[str, re.Pattern]] = []

        self.lines_read       = 0
        self.events_published = 0
        self.lines_skipped    = 0
        self.unk_count        = 0

    async def run(self) -> None:
        print(f"[Replayer] Starting — {self.log_path.name}")
        print(f"[Replayer] Speed: {self.speed} events/sec | Max: {self.max_events or 'unlimited'}")

        self._patterns = load_templates(self.templates_path)

        with self.log_path.open("r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                self.lines_read += 1
                line = raw_line.rstrip("\n")

                m = BLOCK_RE.search(line)
                if not m:
                    self.lines_skipped += 1
                    continue

                block_id  = m.group(1)
                event_id  = match_event_id(line, self._patterns)
                timestamp = _parse_timestamp(line)

                if event_id == "UNK":
                    self.unk_count += 1

                await bus.publish("raw_events", {
                    "line_id":     self.lines_read,
                    "timestamp":   timestamp,
                    "block_id":    block_id,
                    "event_id":    event_id,
                    "raw_line":    line,
                    "replayed_at": time.time(),
                })
                self.events_published += 1

                if self.events_published % 10_000 == 0:
                    unk_pct = self.unk_count / self.events_published * 100
                    print(
                        f"[Replayer] {self.events_published:,} published | "
                        f"skipped={self.lines_skipped:,} | "
                        f"UNK={self.unk_count:,} ({unk_pct:.1f}%)"
                    )

                await asyncio.sleep(self._delay)

                if self.max_events and self.events_published >= self.max_events:
                    print(f"[Replayer] Reached max_events={self.max_events}, stopping.")
                    break

        await bus.publish("raw_events", {
            "block_id": "__EOF__", "line_id": -1,
            "timestamp": None, "event_id": None,
            "raw_line": "", "replayed_at": time.time()
        })
        unk_pct = self.unk_count / self.events_published * 100 if self.events_published else 0
        print(
            f"[Replayer] Done. Published={self.events_published:,} | "
            f"Skipped={self.lines_skipped:,} | "
            f"UNK={self.unk_count:,} ({unk_pct:.1f}%)"
        )

    def stats(self) -> dict:
        return {
            "lines_read":       self.lines_read,
            "events_published": self.events_published,
            "lines_skipped":    self.lines_skipped,
            "unk_count":        self.unk_count,
        }