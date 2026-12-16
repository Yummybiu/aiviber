"""Work log protocol — append-only JSONL file that captures every step of the
Claude Code (executor) ↔ DeepSeek (supervisor) conversation.

Each line is a JSON object with: type, ts, actor, content, meta.
The Live Monitor web panel tails this file and renders the conversation in
real-time via SSE.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

__all__ = ["LOG_PATH", "log_event", "start_session", "end_session", "read_events"]

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "_work_log.jsonl")


def _normalize_path() -> str:
    return os.path.normpath(os.path.abspath(LOG_PATH))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def log_event(event_type: str, actor: str, content: str, **meta) -> dict:
    """Append one event to the work log. Returns the event dict."""
    ev = {
        "type": event_type,
        "ts": _now_iso(),
        "actor": actor,
        "content": content,
        "meta": meta,
    }
    path = _normalize_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        f.flush()
    return ev


def start_session(task: str) -> dict:
    """Begin a new work session."""
    # truncate old log
    path = _normalize_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("")
    return log_event("session_start", "system", task)


def end_session(summary: str = "") -> dict:
    return log_event("session_end", "system", summary)


def read_events() -> list[dict]:
    """Read all events currently in the log (for SSE tailing)."""
    path = _normalize_path()
    if not os.path.exists(path):
        return []
    events = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return events
