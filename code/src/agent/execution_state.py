"""26-state execution phase enum and LangGraph OrchestratorState definitions."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, TypedDict


class ExecutionPhase(str, Enum):
    """Exact 26 execution states for the LangGraph marketing decision orchestrator."""

    RECEIVED = "RECEIVED"
    VALIDATING = "VALIDATING"
    CONTEXT_LOADING = "CONTEXT_LOADING"
    RULE_EXTRACTION = "RULE_EXTRACTION"
    SCOPE_RESOLUTION = "SCOPE_RESOLUTION"
    DELIVERY_RESOLUTION = "DELIVERY_RESOLUTION"
    REPORT_RESOLUTION = "REPORT_RESOLUTION"
    TEMPORAL_VALIDATION = "TEMPORAL_VALIDATION"
    METRIC_VALIDATION = "METRIC_VALIDATION"
    AD_RESOLUTION = "AD_RESOLUTION"
    AD_LIMIT_RESOLUTION = "AD_LIMIT_RESOLUTION"
    AB_TEST_ANALYSIS = "AB_TEST_ANALYSIS"
    MEDIA_RESOLUTION = "MEDIA_RESOLUTION"
    IMAGE_ANALYSIS = "IMAGE_ANALYSIS"
    VIDEO_ANALYSIS = "VIDEO_ANALYSIS"
    CREATIVE_EVIDENCE_BUILDING = "CREATIVE_EVIDENCE_BUILDING"
    PERFORMANCE_ANALYSIS = "PERFORMANCE_ANALYSIS"
    FINANCIAL_CALCULATION = "FINANCIAL_CALCULATION"
    CANDIDATE_GENERATION = "CANDIDATE_GENERATION"
    ALLOCATION_OPTIMIZATION = "ALLOCATION_OPTIMIZATION"
    DECISION_VALIDATION = "DECISION_VALIDATION"
    REPAIR = "REPAIR"
    OUTPUT_FORMATTING = "OUTPUT_FORMATTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"


STANDARD_EXECUTION_SEQUENCE: tuple[ExecutionPhase, ...] = (
    ExecutionPhase.RECEIVED,
    ExecutionPhase.VALIDATING,
    ExecutionPhase.CONTEXT_LOADING,
    ExecutionPhase.RULE_EXTRACTION,
    ExecutionPhase.SCOPE_RESOLUTION,
    ExecutionPhase.DELIVERY_RESOLUTION,
    ExecutionPhase.REPORT_RESOLUTION,
    ExecutionPhase.TEMPORAL_VALIDATION,
    ExecutionPhase.METRIC_VALIDATION,
    ExecutionPhase.AD_RESOLUTION,
    ExecutionPhase.AD_LIMIT_RESOLUTION,
    ExecutionPhase.AB_TEST_ANALYSIS,
    ExecutionPhase.MEDIA_RESOLUTION,
    ExecutionPhase.IMAGE_ANALYSIS,
    ExecutionPhase.VIDEO_ANALYSIS,
    ExecutionPhase.CREATIVE_EVIDENCE_BUILDING,
    ExecutionPhase.PERFORMANCE_ANALYSIS,
    ExecutionPhase.FINANCIAL_CALCULATION,
    ExecutionPhase.CANDIDATE_GENERATION,
    ExecutionPhase.ALLOCATION_OPTIMIZATION,
    ExecutionPhase.DECISION_VALIDATION,
    ExecutionPhase.OUTPUT_FORMATTING,
    ExecutionPhase.COMPLETED,
)


class OrchestratorState(TypedDict, total=False):
    """Typed LangGraph state tracking execution phases, evidence, tools, and decisions."""

    case_id: str
    dataset_dir: str | None
    cache_dir: str | None
    mode: str
    prompt_version: str
    force_sync: bool

    current_state: ExecutionPhase
    completed_states: list[ExecutionPhase]
    pending_states: list[ExecutionPhase]
    skipped_states: list[dict[str, Any]]
    state_transitions: list[dict[str, Any]]

    tool_calls: list[dict[str, Any]]
    evidence_references: list[str]
    evidence_records: list[dict[str, Any]]
    validation_failures: list[str]
    decision_summaries: list[str]

    retry_count: int
    max_retries: int
    tool_iteration_count: int
    max_tool_iterations: int
    execution_duration_ms: float
    started_at_monotonic: float

    dataset_version: str
    model_used: str
    token_usage: dict[str, Any]
    llm_calls_count: int
    reasoning_tokens: int
    cached_input_tokens: int

    sync_report: dict[str, Any]
    request_data: dict[str, Any]
    campaign_brief: dict[str, Any]
    question_rules: dict[str, Any]
    scopes_data: dict[str, Any]
    deliveries_data: dict[str, Any]
    reports_data: dict[str, Any]
    temporal_audit: dict[str, Any]
    metric_quality: dict[str, Any]
    ads_data: dict[str, Any]
    ad_limits_data: dict[str, Any]
    ab_test_data: dict[str, Any]
    media_discovery: dict[str, Any]
    has_images: bool
    has_videos: bool
    has_ab_tests: bool
    image_analyses: list[dict[str, Any]]
    video_analyses: list[dict[str, Any]]
    creative_evidence: dict[str, Any]
    performance_summary: dict[str, Any]
    financial_summary: dict[str, Any]
    candidate_strategy: dict[str, Any]
    optimized_allocations: list[dict[str, Any]]
    decision_draft: dict[str, Any]
    validation_result: dict[str, Any]
    output_row: dict[str, str]
    trace_path: str | None

    clarification_reason: str | None
    failure_reason: str | None
    failure_category: str | None


def create_initial_state(
    case_id: str,
    *,
    dataset_dir: str | None = None,
    cache_dir: str | None = None,
    mode: str = "llm",
    prompt_version: str = "default",
    force_sync: bool = False,
    max_retries: int = 3,
    max_tool_iterations: int = 12,
    dataset_version: str = "unknown",
    model_used: str = "nvidia/nemotron-3.5-lightning-30b-a3b",
) -> OrchestratorState:
    """Create a fresh OrchestratorState initialized at ExecutionPhase.RECEIVED."""
    return OrchestratorState(
        case_id=case_id,
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        mode=mode,
        prompt_version=prompt_version,
        force_sync=force_sync,
        current_state=ExecutionPhase.RECEIVED,
        completed_states=[],
        pending_states=list(STANDARD_EXECUTION_SEQUENCE),
        skipped_states=[],
        state_transitions=[],
        tool_calls=[],
        evidence_references=[],
        evidence_records=[],
        validation_failures=[],
        decision_summaries=[],
        retry_count=0,
        max_retries=max(0, int(max_retries)),
        tool_iteration_count=0,
        max_tool_iterations=max(1, int(max_tool_iterations)),
        execution_duration_ms=0.0,
        started_at_monotonic=time.perf_counter(),
        dataset_version=dataset_version,
        model_used=model_used,
        token_usage={
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cached_input_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_tokens": 0,
            "total_estimated_cost_usd": "0.000000",
        },
        llm_calls_count=0,
        reasoning_tokens=0,
        cached_input_tokens=0,
        has_images=False,
        has_videos=False,
        has_ab_tests=False,
        image_analyses=[],
        video_analyses=[],
        optimized_allocations=[],
        clarification_reason=None,
        failure_reason=None,
        failure_category=None,
    )


def mark_phase_completed(
    state: OrchestratorState,
    phase: ExecutionPhase,
    *,
    summary: str | None = None,
    extra_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an immutable state patch recording completion of a phase and elapsed timing."""
    completed = list(state.get("completed_states", []))
    completed.append(phase)

    pending = [p for p in state.get("pending_states", []) if p != phase]
    transitions = list(state.get("state_transitions", []))
    prev_state = state.get("current_state")
    started = state.get("started_at_monotonic") or time.perf_counter()
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

    transitions.append(
        {
            "from_state": prev_state.value if isinstance(prev_state, ExecutionPhase) else str(prev_state),
            "to_state": phase.value,
            "elapsed_ms": elapsed_ms,
            "summary": summary or "",
        }
    )

    patch: dict[str, Any] = {
        "current_state": phase,
        "completed_states": completed,
        "pending_states": pending,
        "state_transitions": transitions,
        "execution_duration_ms": elapsed_ms,
    }
    if summary:
        summaries = list(state.get("decision_summaries", []))
        summaries.append(summary)
        patch["decision_summaries"] = summaries
    if extra_updates:
        patch.update(extra_updates)
    return patch


def record_skipped_phase(
    state: OrchestratorState,
    phase: ExecutionPhase,
    reason: str,
) -> tuple[list[ExecutionPhase], list[dict[str, Any]]]:
    """Remove a skipped phase from pending_states and record an explicit skip reason."""
    pending = [p for p in state.get("pending_states", []) if p != phase]
    skipped = list(state.get("skipped_states", []))
    skipped.append({"state": phase.value, "reason": reason})
    return pending, skipped
