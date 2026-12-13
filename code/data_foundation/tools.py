"""LangChain @tool wrappers for the deterministic data foundation."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from .config import CACHE_DIR, DATASET_DIR, NORMALIZED_DB_PATH
from .ingestion import sync_dataset


@tool("sync_data_foundation")
def sync_data_foundation_tool(
    dataset_dir: str | None = None,
    cache_dir: str | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Incrementally ingest, schema-validate, and normalize dataset/ into .data_cache/.

    Checks SHA-256 fingerprints against manifest.json at startup and only re-processes
    new or modified data feeds, skipping unchanged files.
    """
    ds = Path(dataset_dir) if dataset_dir else DATASET_DIR
    cd = Path(cache_dir) if cache_dir else CACHE_DIR
    report = sync_dataset(dataset_dir=ds, cache_dir=cd, force_rebuild=force_rebuild)
    return report.model_dump(mode="json")


@tool("build_case_evidence_package")
def build_case_evidence_package_tool(
    case_id: str,
    dataset_dir: str | None = None,
    cache_dir: str | None = None,
    force_sync: bool = False,
) -> dict[str, Any]:
    """Execute the deterministic LangGraph data-foundation pipeline for one case_id."""
    from .graph import run_data_foundation_graph

    ds = Path(dataset_dir) if dataset_dir else DATASET_DIR
    cd = Path(cache_dir) if cache_dir else CACHE_DIR
    pkg = run_data_foundation_graph(
        case_id=case_id,
        dataset_dir=ds,
        cache_dir=cd,
        force_sync=force_sync,
    )
    return pkg.model_dump(mode="json")


@tool("list_cases")
def list_cases_tool(
    dataset_split: str = "scored",
    dataset_dir: str | None = None,
    cache_dir: str | None = None,
) -> list[dict[str, str]]:
    """List case_id, campaign_id, as_of, and objective from the normalized cache."""
    ds = Path(dataset_dir) if dataset_dir else DATASET_DIR
    cd = Path(cache_dir) if cache_dir else CACHE_DIR
    sync_dataset(dataset_dir=ds, cache_dir=cd)
    conn = sqlite3.connect(cd / NORMALIZED_DB_PATH.name)
    conn.row_factory = sqlite3.Row
    try:
        if dataset_split == "all":
            rows = conn.execute(
                "SELECT case_id, dataset_split, campaign_id, as_of, objective FROM requests ORDER BY case_id"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT case_id, dataset_split, campaign_id, as_of, objective FROM requests WHERE dataset_split = ? ORDER BY case_id",
                (dataset_split,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@tool("get_raw_record")
def get_raw_record_tool(
    source_id: str,
    dataset_dir: str | None = None,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Retrieve preserved raw source fields by canonical source_id."""
    ds = Path(dataset_dir) if dataset_dir else DATASET_DIR
    cd = Path(cache_dir) if cache_dir else CACHE_DIR
    sync_dataset(dataset_dir=ds, cache_dir=cd)
    conn = sqlite3.connect(cd / NORMALIZED_DB_PATH.name)
    conn.row_factory = sqlite3.Row
    try:
        prefix_queries = (
            ("case_", "SELECT * FROM requests WHERE case_id = ?"),
            ("scope_", "SELECT * FROM case_scopes WHERE scope_id = ?"),
            ("ad_", "SELECT * FROM ads WHERE ad_id = ?"),
            ("delivery_", "SELECT * FROM deliveries WHERE delivery_id = ?"),
            ("outcome-report_", "SELECT * FROM outcome_reports WHERE report_id = ?"),
            ("secondary-report_", "SELECT * FROM secondary_reports WHERE report_id = ?"),
            ("ad-limit_", "SELECT * FROM ad_limits WHERE limit_id = ?"),
            ("video-segment_", "SELECT * FROM video_segment_metrics WHERE segment_report_id = ?"),
        )
        for prefix, sql in prefix_queries:
            if source_id.startswith(prefix):
                row = conn.execute(sql, (source_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Record not found: {source_id}")
                return dict(row)
        if source_id.startswith("ab-test_"):
            rows = conn.execute(
                "SELECT * FROM ab_tests WHERE comparison_id = ? ORDER BY arm_id, delivery_id",
                (source_id,),
            ).fetchall()
            if not rows:
                raise KeyError(f"Record not found: {source_id}")
            return {"comparison_id": source_id, "arms": [dict(r) for r in rows]}
        raise ValueError(f"Unrecognized source_id prefix: {source_id}")
    finally:
        conn.close()


DATA_FOUNDATION_TOOLS = [
    sync_data_foundation_tool,
    build_case_evidence_package_tool,
    list_cases_tool,
    get_raw_record_tool,
]
