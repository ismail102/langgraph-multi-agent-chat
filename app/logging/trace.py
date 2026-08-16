"""
Structured JSONL trace logger: one line per step (model call, tool call,
routing decision, approval decision). This is the eval harness's data
source and the live trace panel's data source -- both read the same
events, one from the file, the other from the in-memory per-turn buffer.
"""

import json
import threading
import time
from typing import Any

from app.config import TRACE_LOG_PATH

_file_lock = threading.Lock()
_turn_lock = threading.Lock()
_turn_events: dict[str, list[dict]] = {}


def log_event(turn_id: str, node: str, **fields: Any) -> dict:
    event = {"turn_id": turn_id, "node": node, "ts": time.time(), **fields}
    line = json.dumps(event, default=str)
    with _file_lock:
        with open(TRACE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    with _turn_lock:
        _turn_events.setdefault(turn_id, []).append(event)
    return event


def get_turn_trace(turn_id: str) -> list[dict]:
    with _turn_lock:
        return list(_turn_events.get(turn_id, []))


def clear_turn(turn_id: str) -> None:
    with _turn_lock:
        _turn_events.pop(turn_id, None)


def read_all_events() -> list[dict]:
    """Used by the eval harness to compute summary metrics after a run."""
    if not TRACE_LOG_PATH.exists():
        return []
    events = []
    with open(TRACE_LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events
