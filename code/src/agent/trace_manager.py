"""TraceManager persisting sanitized per-case execution traces to UTF-8 LF JSONL."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent.evidence_manager import sanitize_payload, sanitize_text
from src.agent.execution_state import ExecutionPhase, OrchestratorState

_TRACE_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _enum_val(value: Any) -> str:
    return value.value if isinstance(value, ExecutionPhase) else str(value)


class TraceManager:
    """Persists structured per-case execution traces (states, tools, validation, tokens) without CoT."""

    def __init__(self, traces_dir: Path | str) -> None:
        self.traces_dir = Path(traces_dir)

    def trace_path_for(self, case_id: str) -> Path:
        """Return safe per-case JSONL path inside traces_dir."""
        safe_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in case_id.strip())
        if not safe_id:
            safe_id = "unknown_case"
        return self.traces_dir / f"{safe_id}.jsonl"

    def write_case_trace(self, state: OrchestratorState) -> Path:
        """Write complete sanitized execution trace events for one case to JSONL (overwrite per run)."""
        case_id = str(state.get("case_id") or "unknown_case")
        path = self.trace_path_for(case_id)
        path.parent.mkdir(parents=True, exist_ok=True)

        events: list[dict[str, Any]] = []
        now = _utc_now_iso()

        for tr in state.get("state_transitions", []):
            events.append(
                {
                    "event_type": "state_transition",
                    "timestamp": now,
                    "case_id": case_id,
                    "from_state": tr.get("from_state"),
                    "to_state": tr.get("to_state"),
                    "elapsed_ms": tr.get("elapsed_ms", 0.0),
                    "summary": sanitize_text(tr.get("summary", ""), single_line=True),
                }
            )

        for skip in state.get("skipped_states", []):
            events.append(
                {
                    "event_type": "state_skipped",
                    "timestamp": now,
                    "case_id": case_id,
                    "state": skip.get("state"),
                    "reason": sanitize_text(skip.get("reason", ""), single_line=True),
                }
            )

        for tc in state.get("tool_calls", []):
            events.append(
                {
                    "event_type": "tool_call",
                    "timestamp": now,
                    "case_id": case_id,
                    **sanitize_payload(tc),
                }
            )

        if state.get("validation_result"):
            val = sanitize_payload(dict(state["validation_result"]))
            events.append(
                {
                    "event_type": "validation",
                    "timestamp": now,
                    "case_id": case_id,
                    "valid": bool(val.get("valid", False)),
                    "repaired": bool(val.get("repaired", False)),
                    "retry_count": int(state.get("retry_count", 0)),
                    "gate_results": val.get("gate_results", {}),
                    "errors": val.get("errors", []),
                }
            )

        summary_event: dict[str, Any] = {
            "event_type": "run_summary",
            "timestamp": now,
            "case_id": case_id,
            "final_state": _enum_val(state.get("current_state", ExecutionPhase.FAILED)),
            "completed_states": [_enum_val(s) for s in state.get("completed_states", [])],
            "pending_states": [_enum_val(s) for s in state.get("pending_states", [])],
            "skipped_states": sanitize_payload(state.get("skipped_states", [])),
            "tool_calls_count": len(state.get("tool_calls", [])),
            "tool_iteration_count": int(state.get("tool_iteration_count", 0)),
            "evidence_references": list(state.get("evidence_references", [])),
            "validation_failures": [
                sanitize_text(err, single_line=True)
                for err in state.get("validation_failures", [])
            ],
            "retry_count": int(state.get("retry_count", 0)),
            "execution_duration_ms": float(state.get("execution_duration_ms", 0.0)),
            "dataset_version": str(state.get("dataset_version", "unknown")),
            "model_used": str(state.get("model_used", "")),
            "prompt_version": str(state.get("prompt_version", "default")),
            "mode": str(state.get("mode", "llm")),
            "llm_calls_count": int(state.get("llm_calls_count", 0)),
            "reasoning_tokens": int(state.get("reasoning_tokens", 0)),
            "cached_input_tokens": int(state.get("cached_input_tokens", 0)),
            "token_usage": sanitize_payload(state.get("token_usage", {})),
            "decision_summaries": [
                sanitize_text(s, single_line=True)
                for s in state.get("decision_summaries", [])
            ],
            "clarification_reason": sanitize_text(
                state.get("clarification_reason") or "", single_line=True
            )
            or None,
            "failure_reason": sanitize_text(
                state.get("failure_reason") or "", single_line=True
            )
            or None,
            "failure_category": state.get("failure_category"),
        }
        events.append(summary_event)

        lines = [json.dumps(ev, ensure_ascii=False, default=str) for ev in events]
        content = "\n".join(lines) + "\n"
        with _TRACE_LOCK:
            with path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
        return path

    @staticmethod
    def load_trace(path: Path) -> list[dict[str, Any]]:
        """Read back JSONL trace entries from disk."""
        if not path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped:
                entries.append(json.loads(stripped))
        return entries
