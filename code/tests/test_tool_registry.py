"""TDD tests for Task 6: Complete Typed Tool Registry (all 82 spec tools + sync_data_foundation)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from data_foundation.config import DATASET_DIR
from src.llm import LLMResponse
from src.tools import (
    SPEC_TOOL_NAMES_BY_CATEGORY,
    RegisteredTool,
    ToolError,
    ToolRegistry,
    get_default_registry,
    get_startup_tools,
    to_langchain_tools,
)

EXPECTED_82_TOOLS: dict[str, list[str]] = {
    "request": [
        "validate_request",
        "parse_request",
        "load_campaign_brief",
        "extract_question_rules",
        "extract_campaign_objective",
        "extract_metric_requirements",
        "extract_financial_formula",
        "extract_timing_rules",
    ],
    "scope": [
        "load_case_scopes",
        "normalize_scope_dimensions",
        "detect_scope_collisions",
        "resolve_scope_eligibility",
        "resolve_scope_caps",
        "validate_scope_assignment",
    ],
    "delivery": [
        "load_delivery_records",
        "validate_delivery_records",
        "resolve_delivery_duplicates",
        "resolve_delivery_scope_relationships",
    ],
    "report": [
        "load_outcome_reports",
        "load_secondary_reports",
        "resolve_report_versions",
        "resolve_provisional_reports",
        "resolve_settled_reports",
        "filter_reports_as_of",
        "validate_report_effective_dates",
        "reconcile_outcome_reports",
        "validate_metric_quality",
        "aggregate_valid_metrics",
    ],
    "advertisement": [
        "load_ad_catalog",
        "normalize_ad_fields",
        "resolve_ad_media_paths",
        "load_ad_limits",
        "resolve_effective_ad_limits",
        "validate_ad_scope_compatibility",
    ],
    "experiment": [
        "load_ab_tests",
        "resolve_ab_test_arms",
        "validate_randomization",
        "validate_test_comparability",
        "analyze_ab_test",
        "calculate_test_lift",
        "calculate_test_confidence",
        "evaluate_test_settlement_rules",
    ],
    "media": [
        "discover_media_assets",
        "load_media_metadata",
        "inspect_image_asset",
        "inspect_video_asset",
        "extract_video_frames",
        "extract_video_audio",
        "extract_video_transcript",
        "run_ocr",
        "analyze_visual_creative",
        "analyze_video_storyboard",
        "analyze_cta_placement",
        "analyze_brand_visibility",
        "analyze_product_visibility",
        "analyze_message_clarity",
        "analyze_creative_consistency",
        "load_video_segment_metrics",
        "correlate_creative_features_with_performance",
        "build_creative_evidence",
    ],
    "analytics": [
        "build_evidence_package",
        "calculate_metric_statistics",
        "calculate_conversion_rates",
        "calculate_ad_performance",
        "calculate_scope_performance",
        "calculate_creative_performance",
        "calculate_ab_test_performance",
        "calculate_net_value",
        "calculate_ad_contribution",
        "calculate_campaign_costs",
        "calculate_reservation_price",
        "calculate_allocation_value",
    ],
    "decision": [
        "generate_candidate_allocation",
        "optimize_allocation",
        "enforce_scope_capacity",
        "enforce_ad_limits",
        "validate_campaign_constraints",
        "validate_financial_constraints",
        "validate_allocation",
        "repair_allocation",
        "format_final_response",
        "validate_output_schema",
    ],
}


def _sample_image_analysis(ad_id: str = "ad_102", asset_path: str = "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg") -> dict[str, Any]:
    return {
        "asset_id": f"{ad_id}:media_0",
        "ad_id": ad_id,
        "asset_type": "image",
        "main_subject": "Tiramisu milk tea cup with cocoa topping",
        "brand_visible": True,
        "product_visible": True,
        "headline": "Tiramisu Tea Series",
        "cta": {"text": "Order Now", "visible": True, "placement": "bottom_center"},
        "visual_hierarchy": {
            "primary_element": "Beverage cup",
            "secondary_element": "Headline",
            "tertiary_element": "Brand logo",
        },
        "message_clarity": 0.85,
        "campaign_alignment": 0.88,
        "visual_quality": 0.9,
        "strengths": ["Clear product focus"],
        "weaknesses": [],
        "observations": ["High-contrast overlay"],
        "uncertainties": [],
        "confidence": 0.86,
        "ocr_text": ["CHAGEE", "Order Now"],
        "ocr_status": "ok",
        "logo_placement": "top_left",
        "offer_visibility": "visible",
        "distractions": [],
        "model_used": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "asset_path": asset_path,
        "asset_sha256": "abc123",
        "prompt_hash": "def456",
        "cache_hit": True,
    }


def _sample_video_analysis(ad_id: str = "ad_13", asset_path: str = "media/starbucks/scheduled-pickup-1094349916323568.mp4") -> dict[str, Any]:
    return {
        "asset_id": f"{ad_id}:media_0",
        "ad_id": ad_id,
        "asset_type": "video",
        "duration_seconds": 10.0,
        "storyboard": [
            {
                "start_seconds": 0.0,
                "end_seconds": 4.0,
                "scene": "Morning counter line",
                "visual_description": "Customer uses scheduled pickup on mobile app",
                "text_overlay": "Skip the line",
                "brand_visible": True,
            },
            {
                "start_seconds": 4.0,
                "end_seconds": 10.0,
                "scene": "Pickup handoff",
                "visual_description": "Barista hands coffee at pickup counter",
                "text_overlay": "Order ahead",
                "brand_visible": True,
            },
        ],
        "hook_strength": 0.82,
        "message_clarity": 0.86,
        "product_visibility": 0.84,
        "cta_visibility": 0.8,
        "cta_timestamp_seconds": 7.5,
        "campaign_alignment": 0.9,
        "creative_strengths": ["Early brand & app demo"],
        "creative_weaknesses": [],
        "confidence": 0.85,
        "spoken_transcript": None,
        "transcript_status": "no_audio_stream",
        "ocr_overlays": ["Skip the line", "Order ahead"],
        "uncertainties": [],
        "model_used": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "asset_path": asset_path,
        "asset_sha256": "vid123",
        "prompt_hash": "vid456",
        "cache_hit": True,
        "ocr_status": "ok",
        "sampled_frame_timestamps": [0.0, 4.0, 8.0],
        "sampled_frame_count": 3,
        "opening_hook": "Skip the line with scheduled pickup",
        "closing_frame_summary": "Pickup handoff and CTA",
    }


def test_all_82_spec_tools_plus_startup_registered():
    registry = get_default_registry()
    assert isinstance(registry, ToolRegistry)

    all_expected = [name for names in EXPECTED_82_TOOLS.values() for name in names]
    assert len(all_expected) == 82
    assert sum(len(v) for v in SPEC_TOOL_NAMES_BY_CATEGORY.values()) == 82

    for category, expected_names in EXPECTED_82_TOOLS.items():
        cat_tools = registry.list_tools(category=category)
        cat_names = [t.name for t in cat_tools]
        assert cat_names == expected_names, f"Mismatch in category {category}"

    for tool_name in all_expected:
        tool = registry.get(tool_name)
        assert isinstance(tool, RegisteredTool)
        assert tool.name == tool_name
        assert tool.description.strip() != ""
        assert issubclass(tool.input_schema, BaseModel)
        assert issubclass(tool.output_schema, BaseModel)
        assert issubclass(tool.error_schema, ToolError)
        assert "source_ids" in tool.output_schema.model_fields
        lc_tool = tool.as_langchain_tool()
        assert isinstance(lc_tool, BaseTool)
        assert lc_tool.name == tool_name

    # Unified bridge for sync_data_foundation + get_startup_tools()
    sync_tool = registry.get("sync_data_foundation")
    assert isinstance(sync_tool, RegisteredTool)
    assert isinstance(sync_tool.as_langchain_tool(), BaseTool)
    startup = get_startup_tools()
    assert any(t.name == "sync_data_foundation" for t in startup)

    lc_tools = to_langchain_tools()
    assert len(lc_tools) >= 83
    assert all(isinstance(t, BaseTool) for t in lc_tools)
    catalog = registry.describe_catalog()
    assert len(catalog) >= 83


def test_malformed_inputs_rejected_via_error_schema_and_secret_redacted_jsonl(tmp_path: Path):
    cache_dir = tmp_path / ".data_cache"
    log_path = cache_dir / "tool_executions.jsonl"
    registry = get_default_registry()

    # 1. Missing required field -> ToolError validation_error
    res_missing = registry.invoke(
        "validate_request",
        {},
        log_path=log_path,
    )
    assert res_missing["ok"] is False
    assert res_missing["error_code"] == "validation_error"
    assert res_missing["tool_name"] == "validate_request"

    # 2. Invalid alpha type in analyze_ab_test -> ToolError validation_error
    res_bad_type = registry.invoke(
        "analyze_ab_test",
        {"case_id": "case_01", "alpha": "not_a_float", "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert res_bad_type["ok"] is False
    assert res_bad_type["error_code"] == "validation_error"

    # 3. Path traversal in inspect_image_asset -> ToolError path_security_error
    res_traversal = registry.invoke(
        "inspect_image_asset",
        {"media_path": "../../etc/passwd", "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert res_traversal["ok"] is False
    assert res_traversal["error_code"] in {"path_security_error", "validation_error", "execution_error"}

    # 4. Unknown case_id with embedded secret in request_id / extra string -> redacted in JSONL & error
    res_not_found = registry.invoke(
        "parse_request",
        {"case_id": "case_nvapi-supersecretkey12345", "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert res_not_found["ok"] is False
    assert "nvapi-supersecretkey12345" not in res_not_found["message"]

    assert log_path.is_file()
    raw_log = log_path.read_text(encoding="utf-8")
    assert "nvapi-supersecretkey12345" not in raw_log
    assert "***REDACTED***" in raw_log

    entries = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
    assert len(entries) == 4
    for entry in entries:
        assert entry["status"] == "error"
        assert "timestamp" in entry
        assert "tool_name" in entry
        assert "duration_ms" in entry
        assert "source_ids" in entry


def test_end_to_end_tools_on_case_01_and_case_32(tmp_path: Path):
    cache_dir = tmp_path / ".data_cache"
    log_path = cache_dir / "tool_executions.jsonl"
    registry = get_default_registry()

    # Startup sync via unified registry
    sync_out = registry.invoke(
        "sync_data_foundation",
        {"dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert sync_out["ok"] is True
    assert sync_out["status"] == "full_build"

    # Also test LangChain tool invocation directly
    lc_build = registry.get("build_evidence_package").as_langchain_tool()
    pkg_lc_out = lc_build.invoke(
        {"case_id": "case_01", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)}
    )
    assert pkg_lc_out["ok"] is True
    assert "case_01" in pkg_lc_out["source_ids"]

    for case_id in ("case_01", "case_32"):
        common = {"case_id": case_id, "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)}

        # --- 1. Request tools (8) ---
        for tname in EXPECTED_82_TOOLS["request"]:
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert case_id in out["source_ids"] or len(out["source_ids"]) >= 1

        # --- 2. Scope tools (6) ---
        for tname in (
            "load_case_scopes",
            "normalize_scope_dimensions",
            "detect_scope_collisions",
            "resolve_scope_eligibility",
            "resolve_scope_caps",
        ):
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert len(out["source_ids"]) >= 1

        elig_out = registry.invoke("resolve_scope_eligibility", common, log_path=log_path)
        first_scope_id = elig_out["eligible_scopes"][0]["scope_id"]
        val_scope_out = registry.invoke(
            "validate_scope_assignment",
            {**common, "scope_id": first_scope_id},
            log_path=log_path,
        )
        assert val_scope_out["ok"] is True
        assert val_scope_out["valid"] is True

        # --- 3. Delivery tools (4) ---
        for tname in EXPECTED_82_TOOLS["delivery"]:
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert len(out["source_ids"]) >= 1

        # --- 4. Report tools (10) ---
        for tname in EXPECTED_82_TOOLS["report"]:
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert len(out["source_ids"]) >= 1

        # --- 5. Advertisement tools (6) ---
        for tname in EXPECTED_82_TOOLS["advertisement"]:
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert len(out["source_ids"]) >= 1

        # --- 6. Experiment tools (8) ---
        for tname in EXPECTED_82_TOOLS["experiment"]:
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert len(out["source_ids"]) >= 1

        # --- 8. Analytics tools (12) ---
        for tname in (
            "build_evidence_package",
            "calculate_metric_statistics",
            "calculate_conversion_rates",
            "calculate_ad_performance",
            "calculate_scope_performance",
            "calculate_creative_performance",
            "calculate_ab_test_performance",
            "calculate_net_value",
            "calculate_ad_contribution",
            "calculate_campaign_costs",
            "calculate_reservation_price",
        ):
            out = registry.invoke(tname, common, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"
            assert len(out["source_ids"]) >= 1

        # --- 9. Decision tools (10) ---
        cand_out = registry.invoke("generate_candidate_allocation", common, log_path=log_path)
        assert cand_out["ok"] is True

        opt_out = registry.invoke("optimize_allocation", common, log_path=log_path)
        assert opt_out["ok"] is True
        allocs = opt_out["allocations"]
        assert len(allocs) >= 1

        alloc_val_out = registry.invoke(
            "calculate_allocation_value",
            {**common, "allocations": allocs},
            log_path=log_path,
        )
        assert alloc_val_out["ok"] is True

        for tname in (
            "enforce_scope_capacity",
            "enforce_ad_limits",
            "validate_campaign_constraints",
            "validate_financial_constraints",
            "validate_allocation",
            "repair_allocation",
        ):
            out = registry.invoke(tname, {**common, "allocations": allocs}, log_path=log_path)
            assert out["ok"] is True, f"{tname} failed on {case_id}: {out}"

        fmt_out = registry.invoke(
            "format_final_response",
            {
                **common,
                "allocations": allocs,
                "rationale": f"Deterministic allocation for {case_id}.",
            },
            log_path=log_path,
        )
        assert fmt_out["ok"] is True
        assert fmt_out["row"]["case_id"] == case_id

        schema_out = registry.invoke(
            "validate_output_schema",
            {"decision": fmt_out["decision"], "case_id": case_id, "cache_dir": str(cache_dir)},
            log_path=log_path,
        )
        assert schema_out["ok"] is True
        assert schema_out["valid"] is True

    # --- 7. Media tools (18) exercised across case_01 (video) and case_32 (image/carousel) ---
    disc_32 = registry.invoke(
        "discover_media_assets",
        {"case_id": "case_32", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert disc_32["ok"] is True
    assert "ad_104" in disc_32["carousel_ad_ids"]

    meta_32 = registry.invoke(
        "load_media_metadata",
        {"case_id": "case_32", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert meta_32["ok"] is True

    img_path_32 = "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg"
    insp_img = registry.invoke(
        "inspect_image_asset",
        {"media_path": img_path_32, "ad_id": "ad_102", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert insp_img["ok"] is True
    assert insp_img["width"] > 0

    ocr_out = registry.invoke(
        "run_ocr",
        {"media_path": img_path_32, "ad_id": "ad_102", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert ocr_out["ok"] is True
    assert ocr_out["ocr_status"] in {"ok", "no_text_detected", "ocr_unavailable"}

    vid_path_01 = "media/starbucks/scheduled-pickup-1094349916323568.mp4"
    for tname in ("inspect_video_asset", "extract_video_frames", "extract_video_audio", "extract_video_transcript"):
        out = registry.invoke(
            tname,
            {"media_path": vid_path_01, "ad_id": "ad_13", "max_frames": 3, "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
            log_path=log_path,
        )
        assert out["ok"] is True, f"{tname} failed: {out}"

    vsm_01 = registry.invoke(
        "load_video_segment_metrics",
        {"case_id": "case_01", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert vsm_01["ok"] is True

    # VL-backed media analysis tools tested with deterministic mocked NIM vision response
    mock_img_payload = _sample_image_analysis()
    mock_vid_payload = _sample_video_analysis()

    class _FakeNIMClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.ledger = None

        def vision_complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
            prompt_txt = str(args[0]) if args else ""
            payload = mock_vid_payload if "storyboard" in prompt_txt else mock_img_payload
            return LLMResponse(
                content=json.dumps(payload),
                model="nvidia/nemotron-3.5-super-vl-120b-a12b",
                parsed_json=payload,
            )

    with patch("src.media.creative_analyzer.NVIDIANIMClient", _FakeNIMClient):
        vis_out = registry.invoke(
            "analyze_visual_creative",
            {
                "media_path": img_path_32,
                "ad_id": "ad_102",
                "run_ocr": False,
                "dataset_dir": str(DATASET_DIR),
                "cache_dir": str(cache_dir),
            },
            log_path=log_path,
        )
        assert vis_out["ok"] is True
        assert vis_out["analysis"]["ad_id"] == "ad_102"

        vid_sb_out = registry.invoke(
            "analyze_video_storyboard",
            {
                "media_path": vid_path_01,
                "ad_id": "ad_13",
                "run_ocr": False,
                "run_asr": False,
                "max_frames": 3,
                "dataset_dir": str(DATASET_DIR),
                "cache_dir": str(cache_dir),
            },
            log_path=log_path,
        )
        assert vid_sb_out["ok"] is True
        assert vid_sb_out["storyboard_analysis"]["ad_id"] == "ad_13"

    # Creative inspection sub-tools (using extracted image & video creative analyses)
    for tname in (
        "analyze_cta_placement",
        "analyze_brand_visibility",
        "analyze_product_visibility",
        "analyze_message_clarity",
    ):
        out = registry.invoke(
            tname,
            {
                "ad_id": "ad_102",
                "creative_analysis": mock_img_payload,
                "dataset_dir": str(DATASET_DIR),
                "cache_dir": str(cache_dir),
            },
            log_path=log_path,
        )
        assert out["ok"] is True, f"{tname} failed on image: {out}"
        vid_out = registry.invoke(
            tname,
            {
                "ad_id": "ad_13",
                "creative_analysis": mock_vid_payload,
                "dataset_dir": str(DATASET_DIR),
                "cache_dir": str(cache_dir),
            },
            log_path=log_path,
        )
        assert vid_out["ok"] is True, f"{tname} failed on video: {vid_out}"

    cons_out = registry.invoke(
        "analyze_creative_consistency",
        {
            "case_id": "case_32",
            "creative_analyses": [mock_img_payload, _sample_image_analysis(ad_id="ad_104")],
            "dataset_dir": str(DATASET_DIR),
            "cache_dir": str(cache_dir),
        },
        log_path=log_path,
    )
    assert cons_out["ok"] is True

    corr_out = registry.invoke(
        "correlate_creative_features_with_performance",
        {
            "case_id": "case_32",
            "creative_analysis": mock_img_payload,
            "dataset_dir": str(DATASET_DIR),
            "cache_dir": str(cache_dir),
        },
        log_path=log_path,
    )
    assert corr_out["ok"] is True
    assert "not causal performance drivers" in corr_out["disclaimer"]

    ev_out = registry.invoke(
        "build_creative_evidence",
        {
            "case_id": "case_32",
            "creative_analyses": [mock_img_payload],
            "correlations": [corr_out["correlation"]],
            "dataset_dir": str(DATASET_DIR),
            "cache_dir": str(cache_dir),
        },
        log_path=log_path,
    )
    assert ev_out["ok"] is True
    assert "not causal performance drivers" in ev_out["disclaimer"]

    # Verify structured JSONL log captured all successful executions
    log_lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    logged_tools = {ln["tool_name"] for ln in log_lines}
    assert "sync_data_foundation" in logged_tools
    assert "optimize_allocation" in logged_tools
    assert "correlate_creative_features_with_performance" in logged_tools


def test_fix_round_1_regressions(tmp_path: Path):
    cache_dir = tmp_path / ".data_cache"
    log_path = cache_dir / "tool_executions.jsonl"
    registry = get_default_registry()

    registry.invoke(
        "sync_data_foundation",
        {"dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )

    # 1. validate_campaign_constraints strictly checks Gates 1-4 (ignoring Gate 5/6 failures)
    opt_01 = registry.invoke(
        "optimize_allocation",
        {"case_id": "case_01", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    bad_g6_decision = {
        "case_id": "case_01",
        "allocations": opt_01["allocations"],
        "unallocated_budget_usd": opt_01["unallocated_budget_usd"],
        "decision_metrics": [
            {
                "ad_variant_id": "ad_13",
                "scope": {"scope_id": "scope_29"},
                "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "pending"},
                "secondary": {
                    "name": "uninstall_rate",
                    "value": None,
                    "unit": "percent",
                    "operator": "<=",
                    "limit": 10,
                    "meets_limit": None,
                    "status": "pending",
                },
            }
        ],
        "evidence_refs": [{"source_id": "case_01", "record_type": "request", "detail": "Request case_01"}],
        "rationale": "Gate 1-4 valid, Gate 6 pending-value invalid.",
    }
    g14_out = registry.invoke(
        "validate_campaign_constraints",
        {
            "case_id": "case_01",
            "decision": bad_g6_decision,
            "dataset_dir": str(DATASET_DIR),
            "cache_dir": str(cache_dir),
        },
        log_path=log_path,
    )
    assert g14_out["ok"] is True
    assert set(g14_out["validation"]["gate_results"].keys()) == {
        "gate_1_eligibility",
        "gate_2_budget_and_scope_capacity",
        "gate_3_ad_limits",
        "gate_4_temporal_validity",
    }
    assert g14_out["validation"]["valid"] is True
    assert g14_out["validation"]["errors"] == []

    full_val = registry.invoke(
        "validate_allocation",
        {
            "case_id": "case_01",
            "decision": bad_g6_decision,
            "dataset_dir": str(DATASET_DIR),
            "cache_dir": str(cache_dir),
        },
        log_path=log_path,
    )
    assert full_val["validation"]["valid"] is False

    # 2. analyze_creative_consistency fails cleanly when case_id has no creative analyses,
    #    and inspects cached creative analyses when populated via analyze_visual_creative.
    empty_cons = registry.invoke(
        "analyze_creative_consistency",
        {"case_id": "case_32", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert empty_cons["ok"] is False
    assert empty_cons["error_code"] == "validation_error"

    mock_img_payload = _sample_image_analysis()

    class _FakeNIMClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.ledger = None

        def vision_complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content=json.dumps(mock_img_payload),
                model="nvidia/nemotron-3.5-super-vl-120b-a12b",
                parsed_json=mock_img_payload,
            )

    with patch("src.media.creative_analyzer.NVIDIANIMClient", _FakeNIMClient):
        registry.invoke(
            "analyze_visual_creative",
            {
                "media_path": "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg",
                "ad_id": "ad_102",
                "run_ocr": False,
                "dataset_dir": str(DATASET_DIR),
                "cache_dir": str(cache_dir),
            },
            log_path=log_path,
        )

    cached_cons = registry.invoke(
        "analyze_creative_consistency",
        {"case_id": "case_32", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert cached_cons["ok"] is True
    assert len(cached_cons["ad_comparisons"]) >= 1

    # 3. validate_report_effective_dates inspects ad_limits alongside outcome/secondary reports
    eff_out = registry.invoke(
        "validate_report_effective_dates",
        {"case_id": "case_01", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)},
        log_path=log_path,
    )
    assert eff_out["ok"] is True
    assert eff_out["valid"] is True
    assert "active_ad_limit_ids" in eff_out
    assert "upcoming_ad_limit_ids" in eff_out
    assert "excluded_future_ad_limit_ids" in eff_out
    assert len(eff_out["active_ad_limit_ids"]) >= 1

    # 4. validate_output_schema row-mode parity checks case_id, numeric unallocated, rationale newline, pending/null
    bad_row = {
        "case_id": "",
        "allocations_json": "[]",
        "unallocated_budget_usd": "not-a-number",
        "decision_metrics_json": json.dumps(bad_g6_decision["decision_metrics"]),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": "[]",
        "rationale": "Line1\nLine2",
    }
    row_val = registry.invoke("validate_output_schema", {"row": bad_row}, log_path=log_path)
    assert row_val["ok"] is True
    assert row_val["valid"] is False
    assert any("case_id" in e for e in row_val["errors"])
    assert any("unallocated_budget_usd" in e for e in row_val["errors"])
    assert any("rationale" in e for e in row_val["errors"])
    assert any("pending" in e for e in row_val["errors"])

    # 5. ToolRegistry(log_path=...) is honored by as_langchain_tool()
    custom_log = tmp_path / "custom_lc_log.jsonl"
    isolated_reg = ToolRegistry(log_path=custom_log)
    isolated_reg.register(
        RegisteredTool(
            name="ping_tool",
            category="request",
            description="Ping test tool",
            input_schema=registry.get("parse_request").input_schema,
            output_schema=registry.get("parse_request").output_schema,
            func=registry.get("parse_request").func,
        )
    )
    lc_ping = isolated_reg.get("ping_tool").as_langchain_tool()
    lc_res = lc_ping.invoke(
        {"case_id": "case_01", "dataset_dir": str(DATASET_DIR), "cache_dir": str(cache_dir)}
    )
    assert lc_res["ok"] is True
    assert custom_log.is_file()
    assert "ping_tool" in custom_log.read_text(encoding="utf-8")
