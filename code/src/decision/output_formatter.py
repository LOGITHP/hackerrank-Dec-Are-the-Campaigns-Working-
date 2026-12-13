"""Strict HackerRank output.csv serializer and UTF-8 LF writer."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.data.canonical_models import Decision, _decimal_to_json_number

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


def normalize_json_value(value: Any) -> Any:
    """Recursively convert Decimal values cleanly while preserving 0 vs null."""
    if isinstance(value, Decimal):
        return _decimal_to_json_number(value)
    if isinstance(value, dict):
        return {str(k): normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]
    return value


def to_compact_json(payload: Any) -> str:
    """Serialize payload as a compact single-line UTF-8 JSON string."""
    normalized = normalize_json_value(payload)
    serialized = json.dumps(normalized, separators=(",", ":"), ensure_ascii=False)
    return serialized.replace("\r", " ").replace("\n", " ")


def format_challenge_row(decision: Decision) -> dict[str, str]:
    """Format one Decision into the exact 8-column output.csv row dictionary."""
    allocations_payload = [a.to_output_dict() for a in decision.allocations]
    evidence_payload = [
        {"source_id": ref.source_id, "detail": ref.detail}
        for ref in decision.evidence_refs
    ]
    clean_rationale = (
        decision.rationale.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    )
    return {
        "case_id": decision.case_id,
        "allocations_json": to_compact_json(allocations_payload),
        "unallocated_budget_usd": str(_decimal_to_json_number(decision.unallocated_budget_usd)),
        "decision_metrics_json": to_compact_json(decision.decision_metrics),
        "creative_recommendations_json": to_compact_json(decision.creative_recommendations),
        "comparisons_json": to_compact_json(decision.comparisons),
        "evidence_refs_json": to_compact_json(evidence_payload),
        "rationale": clean_rationale,
    }


def write_output_csv(rows: list[dict[str, str]], path: Path) -> None:
    """Write formatted challenge rows as UTF-8 CSV with LF (\\n) line endings."""
    for idx, row in enumerate(rows):
        missing = [col for col in OUTPUT_CSV_COLUMNS if col not in row]
        if missing:
            raise ValueError(f"Row {idx} missing required output.csv columns: {missing}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode="w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(OUTPUT_CSV_COLUMNS),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in OUTPUT_CSV_COLUMNS})
