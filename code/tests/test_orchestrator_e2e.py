"""TDD end-to-end tests for Task 7: 26-state LangGraph Orchestrator, Evidence/Trace Managers & Batch Runner."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from data_foundation.config import DATASET_DIR
from data_foundation.evidence_builder import build_case_evidence_package_direct
from src.agent import (
    EvidenceManager,
    ExecutionPhase,
    OrchestratorState,
    TraceManager,
    build_full_agent_graph,
    create_initial_state,
    run_batch,
    run_case,
)
from src.analytics import analyze_ad_and_scope_performance
from src.config import get_settings, load_prompt_variant
from src.llm import LLMResponse, TokenUsageLedger
from src.llm.llm_client import StructuredOutputError, ToolCallRecord

EXPECTED_26_STATES: list[str] = [
    "RECEIVED",
    "VALIDATING",
    "CONTEXT_LOADING",
    "RULE_EXTRACTION",
    "SCOPE_RESOLUTION",
    "DELIVERY_RESOLUTION",
    "REPORT_RESOLUTION",
    "TEMPORAL_VALIDATION",
    "METRIC_VALIDATION",
    "AD_RESOLUTION",
    "AD_LIMIT_RESOLUTION",
    "AB_TEST_ANALYSIS",
    "MEDIA_RESOLUTION",
    "IMAGE_ANALYSIS",
    "VIDEO_ANALYSIS",
    "CREATIVE_EVIDENCE_BUILDING",
    "PERFORMANCE_ANALYSIS",
    "FINANCIAL_CALCULATION",
    "CANDIDATE_GENERATION",
    "ALLOCATION_OPTIMIZATION",
    "DECISION_VALIDATION",
    "REPAIR",
    "OUTPUT_FORMATTING",
    "COMPLETED",
    "FAILED",
    "NEEDS_CLARIFICATION",
]


class _FakeNIMClient:
    """Deterministic mock of NVIDIANIMClient recording token ledger usage and tool loops."""

    def __init__(
        self,
        *,
        strategy_payloads: list[dict] | None = None,
        tool_call_sequence: list[list[dict]] | None = None,
        secret_leak_check: str = "nvapi-FAKE-SECRET-DO-NOT-LEAK",
    ) -> None:
        self.settings = get_settings()
        self.ledger = TokenUsageLedger()
        self._strategy_payloads = list(strategy_payloads or [])
        self._tool_call_sequence = list(tool_call_sequence or [])
        self._secret = secret_leak_check
        self.chat_calls = 0
        self.vision_calls = 0

    def chat_with_tools(self, messages, tools, *, model=None, request_id=None, **kwargs) -> LLMResponse:
        del messages, tools, kwargs
        used_model = model or self.settings.nvidia_main_model
        idx = self.chat_calls
        self.chat_calls += 1

        if idx < len(self._tool_call_sequence) and self._tool_call_sequence[idx]:
            calls = [
                ToolCallRecord(
                    id=f"call_{idx}_{j}",
                    name=c["name"],
                    arguments=c.get("arguments", {}),
                )
                for j, c in enumerate(self._tool_call_sequence[idx])
            ]
            cost = self.ledger.record_call(
                model=used_model,
                prompt_tokens=120,
                completion_tokens=40,
                latency_ms=12.5,
                request_id=request_id,
            )
            return LLMResponse(
                content="",
                tool_calls=calls,
                model=used_model,
                prompt_tokens=120,
                completion_tokens=40,
                total_tokens=160,
                estimated_cost_usd=cost,
                finish_reason="tool_calls",
            )

        payload_idx = max(0, idx - len(self._tool_call_sequence))
        if payload_idx < len(self._strategy_payloads):
            body = self._strategy_payloads[payload_idx]
        else:
            body = {
                "rationale": "Grounded allocation using confirmed metrics meeting secondary guardrails.",
                "creative_recommendations": [],
                "comparisons": [],
                "use_proposed_allocations": False,
            }
        # Inject hidden <think> chain-of-thought and secret marker to verify stripping/redaction
        raw_content = (
            f"<think>Hidden chain-of-thought reasoning with {self._secret} should never leak.</think>\n"
            + json.dumps(body)
        )
        cost = self.ledger.record_call(
            model=used_model,
            prompt_tokens=300,
            completion_tokens=100,
            cached_input_tokens=40,
            reasoning_tokens=25,
            latency_ms=25.0,
            request_id=request_id,
        )
        return LLMResponse(
            content=raw_content,
            parsed_json=body,
            model=used_model,
            prompt_tokens=300,
            completion_tokens=100,
            cached_input_tokens=40,
            reasoning_tokens=25,
            total_tokens=400,
            estimated_cost_usd=cost,
            finish_reason="stop",
        )

    def chat_complete(self, messages, *, model=None, request_id=None, **kwargs) -> LLMResponse:
        return self.chat_with_tools(messages, [], model=model, request_id=request_id, **kwargs)

    def vision_complete(
        self,
        prompt,
        *,
        images=(),
        storyboard_frames=(),
        model=None,
        request_id=None,
        **kwargs,
    ) -> LLMResponse:
        del prompt, kwargs
        self.vision_calls += 1
        used_model = model or self.settings.nvidia_vision_model
        if storyboard_frames:
            payload = {
                "storyboard": [
                    {
                        "start_seconds": 0.0,
                        "end_seconds": 3.0,
                        "scene": "Opening hook",
                        "visual_description": "Coffee cup shown on counter",
                        "text_overlay": "Order ahead",
                        "brand_visible": True,
                    }
                ],
                "hook_strength": 0.82,
                "message_clarity": 0.85,
                "product_visibility": 0.9,
                "cta_visibility": 0.8,
                "cta_timestamp_seconds": 3.0,
                "campaign_alignment": 0.88,
                "creative_strengths": ["Clear product shot"],
                "creative_weaknesses": ["CTA appears after opening"],
                "confidence": 0.86,
                "opening_hook": "Product close-up",
                "closing_frame_summary": "Order ahead in the app",
            }
        else:
            payload = {
                "main_subject": "Featured product creative",
                "brand_visible": True,
                "product_visible": True,
                "headline": "Order ahead",
                "cta": {"text": "Order Now", "visible": True, "placement": "bottom_center"},
                "visual_hierarchy": {"primary_element": "Product", "secondary_element": "CTA"},
                "message_clarity": 0.85,
                "campaign_alignment": 0.88,
                "visual_quality": 0.84,
                "strengths": ["Clear brand logo"],
                "weaknesses": [],
                "observations": [f"Inspected {len(images)} image(s)"],
                "uncertainties": [],
                "confidence": 0.85,
            }
        cost = self.ledger.record_call(
            model=used_model,
            prompt_tokens=200,
            completion_tokens=90,
            latency_ms=30.0,
            request_id=request_id,
        )
        return LLMResponse(
            content=json.dumps(payload),
            parsed_json=payload,
            model=used_model,
            prompt_tokens=200,
            completion_tokens=90,
            total_tokens=290,
            estimated_cost_usd=cost,
            finish_reason="stop",
        )


def test_execution_phase_has_all_26_states_and_state_fields() -> None:
    actual = [phase.value for phase in ExecutionPhase]
    assert actual == EXPECTED_26_STATES
    assert len(actual) == 26

    state: OrchestratorState = create_initial_state(
        "case_01",
        dataset_version="v-test",
        model_used="nvidia/nemotron-3.5-lightning-30b-a3b",
    )
    required_keys = {
        "current_state",
        "completed_states",
        "pending_states",
        "tool_calls",
        "evidence_references",
        "validation_failures",
        "retry_count",
        "execution_duration_ms",
        "dataset_version",
        "model_used",
        "token_usage",
    }
    assert required_keys.issubset(state.keys())
    assert state["current_state"] == ExecutionPhase.RECEIVED
    assert state["retry_count"] == 0
    assert state["dataset_version"] == "v-test"
    assert isinstance(EvidenceManager(case_id="case_01"), EvidenceManager)
    assert isinstance(TraceManager(traces_dir=Path(".data_cache/traces")), TraceManager)


def test_orchestrator_e2e_mocked_llm_with_video_and_ab(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / ".data_cache"
    active_secret = "nvapi-LIVE-TEST-REDACT-999"
    monkeypatch.setenv("NVIDIA_API_KEY", active_secret)
    fake_llm = _FakeNIMClient(
        tool_call_sequence=[
            [{"name": "calculate_ad_performance", "arguments": {"case_id": "case_01", "cache_dir": str(cache_dir)}}]
        ],
        strategy_payloads=[
            {
                "rationale": (
                    f"Use Boston text (ad_12) at $55 and Seattle video (ad_13) at $110; "
                    f"key={active_secret} must be redacted."
                ),
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_13",
                        "element": "video opening",
                        "reference": "00:03-00:04",
                        "proposed_change": "Open with the Order ahead phone shot.",
                        "source_id": "video-segment_02",
                    }
                ],
                "comparisons": [],
                "use_proposed_allocations": False,
            }
        ],
        secret_leak_check=active_secret,
    )

    result = run_case(
        "case_01",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=fake_llm,
        mode="llm",
    )

    assert result.case_id == "case_01"
    assert result.final_state == ExecutionPhase.COMPLETED
    assert result.status == "COMPLETED"
    assert result.validation_result["valid"] is True
    assert result.csv_row is not None

    # Verify dependency transitions and multimodal execution for case_01 (has video + AB, no active images)
    completed_values = [s.value if isinstance(s, ExecutionPhase) else str(s) for s in result.completed_states]
    assert completed_values[0] == "RECEIVED"
    assert "VALIDATING" in completed_values
    assert "VIDEO_ANALYSIS" in completed_values
    assert "AB_TEST_ANALYSIS" in completed_values
    assert "DECISION_VALIDATION" in completed_values
    assert "OUTPUT_FORMATTING" in completed_values
    skipped_01 = {item["state"]: item["reason"] for item in result.skipped_states}
    assert "IMAGE_ANALYSIS" in skipped_01
    assert completed_values.index("RECEIVED") < completed_values.index("CONTEXT_LOADING")
    assert completed_values.index("SCOPE_RESOLUTION") < completed_values.index("DELIVERY_RESOLUTION")
    assert completed_values.index("PERFORMANCE_ANALYSIS") < completed_values.index("CANDIDATE_GENERATION")
    assert completed_values.index("ALLOCATION_OPTIMIZATION") < completed_values.index("DECISION_VALIDATION")

    # Verify optimal allocation matches sample_output.csv for case_01
    alloc_map = {
        (item["scope"]["scope_id"], item["ad_variant_id"]): Decimal(str(item["allocation_usd"]))
        for item in json.loads(result.csv_row["allocations_json"])
    }
    assert alloc_map == {("scope_110", "ad_12"): Decimal("55"), ("scope_29", "ad_13"): Decimal("110")}
    assert Decimal(result.csv_row["unallocated_budget_usd"]) == Decimal("15")

    # Verify trace JSONL & token usage ledger without chain-of-thought or secret leaks
    assert result.trace_path is not None and result.trace_path.is_file()
    trace_text = result.trace_path.read_text(encoding="utf-8")
    assert "<think>" not in trace_text.lower()
    assert "Hidden chain-of-thought" not in trace_text
    assert active_secret not in trace_text
    assert "<think>" not in result.csv_row["rationale"].lower()
    assert active_secret not in result.csv_row["rationale"]
    assert "***REDACTED***" in result.csv_row["rationale"]
    assert result.token_usage["total_tokens"] > 0
    assert result.token_usage["total_calls"] >= 2
    assert result.llm_calls_count == result.token_usage["total_calls"]
    assert result.reasoning_tokens >= 25
    assert result.cached_input_tokens >= 40

    # Verify video_segment and creative_analysis citations were wired into evidence_refs_json
    ev_ids = {item["source_id"] for item in json.loads(result.csv_row["evidence_refs_json"])}
    assert "video-segment_02" in ev_ids
    assert "ad_13" in ev_ids


def test_orchestrator_conditional_skip_no_video_and_text_only(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"

    # case_02 has image assets but NO .mp4 video assets and NO A/B comparisons
    res_no_vid = run_case(
        "case_02",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=_FakeNIMClient(),
        mode="llm",
    )
    assert res_no_vid.final_state == ExecutionPhase.COMPLETED
    completed_02 = [s.value if isinstance(s, ExecutionPhase) else str(s) for s in res_no_vid.completed_states]
    assert "IMAGE_ANALYSIS" in completed_02
    assert "VIDEO_ANALYSIS" not in completed_02
    assert "AB_TEST_ANALYSIS" not in completed_02
    skipped_02 = {item["state"]: item["reason"] for item in res_no_vid.skipped_states}
    assert "VIDEO_ANALYSIS" in skipped_02
    assert "AB_TEST_ANALYSIS" in skipped_02

    # case_14 is text-only (no image or video media assets on disk)
    res_text_only = run_case(
        "case_14",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=_FakeNIMClient(),
        mode="llm",
    )
    assert res_text_only.final_state == ExecutionPhase.COMPLETED
    completed_14 = [s.value if isinstance(s, ExecutionPhase) else str(s) for s in res_text_only.completed_states]
    assert "IMAGE_ANALYSIS" not in completed_14
    assert "VIDEO_ANALYSIS" not in completed_14
    skipped_14 = {item["state"]: item["reason"] for item in res_text_only.skipped_states}
    assert "IMAGE_ANALYSIS" in skipped_14
    assert "VIDEO_ANALYSIS" in skipped_14


def test_orchestrator_bounded_loop_and_repair(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"

    # 1. Mock LLM proposes an initially INVALID allocation (exceeds scope_110 / ad_12 cap of $55 -> $999!)
    # Graph must route DECISION_VALIDATION -> REPAIR -> DECISION_VALIDATION -> OUTPUT_FORMATTING -> COMPLETED
    invalid_proposal_llm = _FakeNIMClient(
        strategy_payloads=[
            {
                "rationale": "Initially over-allocated candidate to test repair recovery.",
                "proposed_allocations": [
                    {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 999}
                ],
                "use_proposed_allocations": True,
                "creative_recommendations": [],
                "comparisons": [],
            }
        ]
    )
    repaired_res = run_case(
        "case_01",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=invalid_proposal_llm,
        mode="llm",
    )
    assert repaired_res.final_state == ExecutionPhase.COMPLETED
    assert repaired_res.retry_count >= 1
    assert len(repaired_res.validation_failures) >= 1
    assert any(
        (s.value if isinstance(s, ExecutionPhase) else str(s)) == "REPAIR"
        for s in repaired_res.completed_states
    )
    assert repaired_res.validation_result["valid"] is True
    assert repaired_res.validation_result["repaired"] is True

    # 2. Infinite tool-calling loop protection: LLM keeps requesting tools past max_tool_iterations=3
    infinite_tool_llm = _FakeNIMClient(
        tool_call_sequence=[
            [{"name": "calculate_ad_performance", "arguments": {"case_id": "case_02", "cache_dir": str(cache_dir)}}]
            for _ in range(20)
        ]
    )
    bounded_res = run_case(
        "case_02",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=infinite_tool_llm,
        mode="llm",
        max_tool_iterations=3,
    )
    assert bounded_res.final_state == ExecutionPhase.COMPLETED
    assert infinite_tool_llm.chat_calls <= 4  # 3 tool iterations + 1 finalization max
    assert bounded_res.tool_iteration_count <= 3

    # 3. Hard failure termination when max_retries=0 and candidate is invalid
    unrepairable_llm = _FakeNIMClient(
        strategy_payloads=[
            {
                "rationale": "Invalid over-budget proposal with repair disabled.",
                "proposed_allocations": [
                    {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 999}
                ],
                "use_proposed_allocations": True,
            }
        ]
    )
    failed_res = run_case(
        "case_01",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=unrepairable_llm,
        mode="llm",
        max_retries=0,
    )
    assert failed_res.final_state == ExecutionPhase.FAILED
    assert failed_res.status == "FAILED"
    assert len(failed_res.validation_failures) >= 1


def test_orchestrator_needs_clarification_on_missing_financial_input(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"
    graph = build_full_agent_graph(llm_client=_FakeNIMClient(), mode="deterministic")

    # Build real net_value case and strip its unit value so critical financial input is missing
    pkg = build_case_evidence_package_direct("case_59", dataset_dir=DATASET_DIR, cache_dir=cache_dir)
    stripped_deliveries = [
        d.model_copy(
            update={
                "active_ad_limit": (
                    d.active_ad_limit.model_copy(update={"signed_contribution_per_order_usd": None})
                    if d.active_ad_limit is not None
                    else None
                )
            }
        )
        for d in pkg.deliveries
    ]
    broken_pkg = pkg.model_copy(
        update={
            "request": pkg.request.model_copy(update={"outcome_value_usd": None}),
            "deliveries": stripped_deliveries,
            "instructions": pkg.instructions.model_copy(
                update={
                    "per_ad_unit_value_usd": {},
                    "signed_contribution_per_order_usd": {},
                }
            ),
        }
    )

    with patch("src.agent.orchestrator._load_package_for_case", return_value=broken_pkg):
        initial = create_initial_state(
            "case_59",
            dataset_dir=str(DATASET_DIR),
            cache_dir=str(cache_dir),
            mode="deterministic",
        )
        final_state = graph.invoke(initial)

    assert final_state["current_state"] == ExecutionPhase.NEEDS_CLARIFICATION
    assert final_state["clarification_reason"]
    assert final_state["decision_draft"]["status"] == "NEEDS_CLARIFICATION"
    assert final_state["decision_draft"]["allocations"] == []


def test_batch_runner_writes_valid_output_csv_and_cli(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"
    out_csv = tmp_path / "output.csv"
    fake_llm = _FakeNIMClient()

    summary = run_batch(
        dataset_split="sample",
        case_ids=["case_01", "case_02", "case_03"],
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        output_path=out_csv,
        llm_client=fake_llm,
        mode="llm",
    )

    assert summary["total_cases"] == 3
    assert summary["completed_cases"] == 3
    assert summary["failed_cases"] == 0
    assert out_csv.is_file()

    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")

    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as fh:
        expected_reader = csv.DictReader(fh)
        expected_fieldnames = list(expected_reader.fieldnames or [])
        sample_by_id = {r["case_id"]: r for r in expected_reader}

    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == 3
    assert list(rows[0].keys()) == expected_fieldnames

    for row in rows:
        cid = row["case_id"]
        assert json.loads(row["allocations_json"])
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            assert "\n" not in row[col]
            parsed = json.loads(row[col])
            assert isinstance(parsed, list)
        actual_allocs = {
            (a["scope"]["scope_id"], a["ad_variant_id"]): Decimal(str(a["allocation_usd"]))
            for a in json.loads(row["allocations_json"])
        }
        expected_allocs = {
            (a["scope"]["scope_id"], a["ad_variant_id"]): Decimal(str(a["allocation_usd"]))
            for a in json.loads(sample_by_id[cid]["allocations_json"])
        }
        assert actual_allocs == expected_allocs
        assert Decimal(row["unallocated_budget_usd"]) == Decimal(
            sample_by_id[cid]["unallocated_budget_usd"]
        )


def test_cli_entrypoint_flags(tmp_path: Path, capsys) -> None:
    import main as cli_main

    out_csv = tmp_path / "cli_output.csv"
    rc = cli_main.main(
        [
            "--run-sample",
            "--limit",
            "1",
            "--mode",
            "deterministic",
            "--output",
            str(out_csv),
            "--evaluate",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["batch_run"]["total_cases"] == 1
    assert captured["batch_run"]["completed_cases"] == 1
    assert captured["evaluation"]["valid"] is True
    assert out_csv.is_file()


def test_deterministic_mode_ignores_llm_and_vl_chat_ledger_accumulates(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"

    # 1. mode="deterministic" must ignore a passed llm_client completely
    det_llm = _FakeNIMClient()
    det_res = run_case(
        "case_02",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=det_llm,
        mode="deterministic",
    )
    assert det_res.final_state == ExecutionPhase.COMPLETED
    assert det_llm.chat_calls == 0
    assert det_llm.vision_calls == 0
    assert det_res.llm_calls_count == 0

    # 2. mode="llm" on image case accumulates both VL vision_complete + chat_with_tools calls in ledger
    vl_chat_llm = _FakeNIMClient()
    llm_res = run_case(
        "case_02",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=vl_chat_llm,
        mode="llm",
    )
    assert llm_res.final_state == ExecutionPhase.COMPLETED
    assert vl_chat_llm.vision_calls >= 1
    assert vl_chat_llm.chat_calls >= 1
    assert llm_res.token_usage["total_calls"] == vl_chat_llm.vision_calls + vl_chat_llm.chat_calls
    assert llm_res.llm_calls_count == llm_res.token_usage["total_calls"]


def test_malformed_proposed_allocations_and_grounded_test_financials(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"

    # Malformed proposed_allocations should fall back safely to OR-Tools without ValidationError crash
    malformed_llm = _FakeNIMClient(
        strategy_payloads=[
            {
                "rationale": "Malformed allocation payload should recover cleanly.",
                "proposed_allocations": [{"bad_field": "oops", "allocation_usd": "not_a_number"}],
                "use_proposed_allocations": True,
                "creative_recommendations": [],
                "comparisons": [],
            }
        ]
    )
    res = run_case(
        "case_01",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=malformed_llm,
        mode="llm",
    )
    assert res.final_state == ExecutionPhase.COMPLETED
    assert res.validation_result["valid"] is True
    assert len(res.allocations) == 2

    # Grounded deterministic test financials always override LLM-hallucinated test costs/budgets (case_138)
    pkg_138 = build_case_evidence_package_direct("case_138", dataset_dir=DATASET_DIR, cache_dir=cache_dir)
    perf_138 = analyze_ad_and_scope_performance(pkg_138)
    expected_slot = perf_138.financial_evaluation.recommended_test_slot or perf_138.financial_evaluation.test_slot_evaluations[0]
    hallucinated_cmp = [
        {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["A", "B"],
            "varied": ["opening"],
            "held_fixed": ["audience", "offer"],
            "estimated_cost_usd": 99999,
            "available_for_test_usd": 1,
            "fits_budget": not bool(expected_slot.fits_budget),
            "fits_deadline": not bool(expected_slot.fits_deadline),
        }
    ]
    grounded = EvidenceManager.build_comparisons(
        pkg_138, perf_138, llm_comparisons=hallucinated_cmp
    )
    proposed = next(c for c in grounded if c["status"] == "proposed")
    assert Decimal(str(proposed["estimated_cost_usd"])) == expected_slot.total_test_cost_usd
    assert Decimal(str(proposed["available_for_test_usd"])) == expected_slot.available_for_test_usd
    assert proposed["fits_budget"] is expected_slot.fits_budget
    assert proposed["fits_deadline"] is expected_slot.fits_deadline

    # When deterministic test financials are absent (case_636), hallucinated LLM cost fields are stripped
    pkg_636 = build_case_evidence_package_direct("case_636", dataset_dir=DATASET_DIR, cache_dir=cache_dir)
    perf_636 = analyze_ad_and_scope_performance(pkg_636)
    stripped_cmp = EvidenceManager.build_comparisons(
        pkg_636, perf_636, llm_comparisons=hallucinated_cmp
    )
    proposed_636 = next(c for c in stripped_cmp if c["status"] == "proposed")
    assert "estimated_cost_usd" not in proposed_636
    assert "fits_budget" not in proposed_636


def test_llm_error_routes_to_failed_with_trace_and_excludes_from_output_csv(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".data_cache"
    out_csv = tmp_path / "output.csv"
    out_csv.write_text("stale,content\n1,2\n", encoding="utf-8")

    class _FailingLLM(_FakeNIMClient):
        def chat_with_tools(self, messages, tools, **kwargs):
            raise StructuredOutputError("Simulated unrecoverable JSON failure")

    summary = run_batch(
        dataset_split="sample",
        case_ids=["case_02"],
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        output_path=out_csv,
        llm_client=_FailingLLM(),
        mode="llm",
    )
    assert summary["total_cases"] == 1
    assert summary["failed_cases"] == 1
    assert summary["rows_written"] == 0
    res_item = summary["results"][0]
    assert res_item["final_state"] == "FAILED"
    assert res_item["failure_category"] == "structured_output_error"
    assert Path(res_item["trace_path"]).is_file()

    # output.csv must be overwritten with clean 8-column header (no stale content, no failed row)
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("case_id,allocations_json,")


def test_prompt_variants_reasoning_only_mode_and_cli_benchmark_flags(tmp_path: Path, capsys) -> None:
    import main as cli_main

    for ver in ("default", "v1", "v2", "v3", "v4"):
        text = load_prompt_variant(ver)
        assert len(text) > 50

    cache_dir = tmp_path / ".data_cache"
    reasoning_llm = _FakeNIMClient()
    res = run_case(
        "case_02",
        dataset_dir=DATASET_DIR,
        cache_dir=cache_dir,
        llm_client=reasoning_llm,
        mode="llm_reasoning_only",
        model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        prompt_version="v4",
    )
    assert res.final_state == ExecutionPhase.COMPLETED
    assert res.model_used == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    assert res.prompt_version == "v4"
    assert reasoning_llm.vision_calls == 0
    assert reasoning_llm.chat_calls == 1

    out_csv = tmp_path / "bench_out.csv"
    rc = cli_main.main(
        [
            "--run-sample",
            "--limit",
            "1",
            "--mode",
            "deterministic",
            "--model",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "--prompt-version",
            "v2",
            "--max-tool-iterations",
            "5",
            "--output",
            str(out_csv),
            "--evaluate",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["batch_run"]["prompt_version"] == "v2"
    assert payload["batch_run"]["model_used"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert payload["evaluation"]["valid"] is True


def test_llm_client_extracts_cached_and_reasoning_tokens_and_benchmark_pricing() -> None:
    from types import SimpleNamespace

    from src.llm.llm_client import DEFAULT_MODEL_PRICING, NVIDIANIMClient

    for model_id in (
        "thinkingmachines/inkling-2-mini",
        "thinkingmachines/inkling-2-small",
        "minimaxai/minimax-m3.1-flash",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia/nemotron-3-ultra-550b-a55b",
    ):
        assert model_id in DEFAULT_MODEL_PRICING

    fake_openai = SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[])),
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    id="resp_1",
                    model=kwargs["model"],
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content='{"ok": true}', tool_calls=None),
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=200,
                        completion_tokens=80,
                        total_tokens=280,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=50),
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
                    ),
                )
            )
        ),
    )
    client = NVIDIANIMClient(client=fake_openai)
    resp = client.chat_complete(
        [{"role": "user", "content": "hi"}],
        model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        expect_json=True,
    )
    assert resp.cached_input_tokens == 50
    assert resp.reasoning_tokens == 30
    summary = client.ledger.get_summary()
    assert summary.total_cached_input_tokens == 50
    assert summary.total_reasoning_tokens == 30


def test_build_default_llm_client_and_aiza_secret_redaction() -> None:
    from src.config import get_settings
    from src.llm.llm_client import build_default_llm_client
    from src.llm.retry_handler import redact_secrets

    cfg = get_settings().model_copy(
        update={
            "nvidia_api_key": "",
            "gemini_api_key": "AIzaFakePrimaryKey1234567890",
            "gemini_api_keys": ("AIzaFakePrimaryKey1234567890", "AIzaFakeSecondaryKey987654"),
            "nvidia_main_model": "gemini-3.5-flash-lite",
            "nvidia_vision_model": "gemini-3.5-flash-lite",
            "llm_max_retries": 2,
        }
    )
    client = build_default_llm_client(cfg)
    assert client is not None
    assert "gemini-3.1-flash-lite" in client._fallback_chat_models
    assert "gemini-3.1-flash-lite" in client._fallback_vision_models
    assert client._retry_config.max_retries == 4
    assert client._retry_config.max_wait_seconds == 35.0
    assert "AIzaFakeSecondaryKey987654" in client._secrets()

    redacted = redact_secrets("failed with key AIzaFakeUnlistedKey1234567890ab")
    assert "AIzaFakeUnlistedKey" not in redacted
    assert "***REDACTED***" in redacted
