"""End-to-end LangGraph & 537-case verification against sample_output.csv."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

from data_foundation.config import DATASET_DIR
from data_foundation.graph import run_data_foundation_graph
from data_foundation.tools import (
    build_case_evidence_package_tool,
    get_raw_record_tool,
    list_cases_tool,
    sync_data_foundation_tool,
)


def test_langgraph_tools_and_startup_skip(tmp_path: Path):
    cache_dir = tmp_path / ".data_cache"
    r1 = sync_data_foundation_tool.invoke({"cache_dir": str(cache_dir)})
    assert r1["status"] == "full_build"

    # Graph run immediately skips ingestion since dataset is unchanged
    pkg = run_data_foundation_graph("case_01", dataset_dir=DATASET_DIR, cache_dir=cache_dir)
    assert pkg.sync_status == "skipped_unchanged"
    assert pkg.case_id == "case_01"

    # Tool wrapper returns full serializable package
    pkg_dict = build_case_evidence_package_tool.invoke(
        {"case_id": "case_32", "cache_dir": str(cache_dir)}
    )
    assert pkg_dict["case_id"] == "case_32"
    ad104 = next(a for a in pkg_dict["campaign_ads"] if a["ad_id"] == "ad_104")
    assert ad104["is_carousel"] is True
    assert len(ad104["media_assets"]) == 3

    # Raw record preservation tool check
    raw_scope = get_raw_record_tool.invoke(
        {"source_id": "scope_01", "cache_dir": str(cache_dir)}
    )
    assert raw_scope["raw_age_band"] == "25–44"
    assert raw_scope["norm_age_band"] == "25-44"


def test_all_537_cases_build_and_match_sample_metrics(tmp_path: Path):
    cache_dir = tmp_path / ".data_cache"
    cases = list_cases_tool.invoke({"dataset_split": "all", "cache_dir": str(cache_dir)})
    assert len(cases) == 537

    built = {}
    for row in cases:
        pkg = run_data_foundation_graph(row["case_id"], dataset_dir=DATASET_DIR, cache_dir=cache_dir)
        assert pkg.case_id == row["case_id"]
        assert pkg.evidence_refs_index[row["case_id"]]
        built[row["case_id"]] = pkg

    # Verify deterministic metric calculations against all 37 sample_output.csv cases
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as fh:
        sample_rows = list(csv.DictReader(fh))
    assert len(sample_rows) == 37

    for row in sample_rows:
        cid = row["case_id"]
        pkg = built[cid]
        by_sa = {(s.scope_id, s.ad_id): s for s in pkg.variant_scope_summaries}

        for dm in json.loads(row["decision_metrics_json"]):
            key = (dm["scope"]["scope_id"], dm["ad_variant_id"])
            summary = by_sa[key]
            assert summary.primary_status == dm["primary"]["status"], f"{cid} {key} primary status mismatch"
            if dm["primary"]["value"] is not None:
                assert abs(summary.primary_metric_value - Decimal(str(dm["primary"]["value"]))) <= Decimal("0.02"), (
                    f"{cid} {key} primary value mismatch: {summary.primary_metric_value} vs {dm['primary']['value']}"
                )
            assert summary.secondary_status == dm["secondary"]["status"], f"{cid} {key} secondary status mismatch"
            assert summary.secondary_meets_limit == dm["secondary"]["meets_limit"], (
                f"{cid} {key} meets_limit mismatch"
            )
            if dm["secondary"]["value"] is not None:
                assert abs(
                    summary.secondary_metric_value_pct - Decimal(str(dm["secondary"]["value"]))
                ) <= Decimal("0.02"), f"{cid} {key} secondary value mismatch"
