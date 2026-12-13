"""Structured JSONL audit logging for data foundation operations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import AUDIT_LOG_PATH


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def append_audit_event(
    *,
    event_type: str,
    status: str,
    details: dict[str, Any],
    audit_path: Path = AUDIT_LOG_PATH,
) -> None:
    """Append a single UTF-8 LF JSON line to the persistent audit log."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": utc_now_iso(),
        "event_type": event_type,
        "status": status,
        "details": details,
    }
    with audit_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
