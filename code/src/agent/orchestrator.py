"""LangGraph 26-state Marketing Campaign Decision Orchestrator."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from data_foundation.evidence_builder import build_case_evidence_package_direct
from data_foundation.models import CaseEvidencePackage
from src.agent.evidence_manager import EvidenceManager, sanitize_payload, sanitize_text
from src.agent.execution_state import (
    ExecutionPhase,
    OrchestratorState,
    mark_phase_completed,
)
from src.agent.trace_manager import TraceManager
from src.analytics import PerformanceSummary, analyze_ad_and_scope_performance
from src.config import Settings, load_prompt_variant
from src.data.canonical_models import Allocation, Decision, EvidenceRecord
from src.decision.output_formatter import format_challenge_row
from src.decision.validator import (
    DecisionValidator,
    compute_allocation_objective_value,
    extract_forbidden_temporal_source_ids,
)
from src.llm.llm_client import (
    LLMClientError,
    NVIDIANIMClient,
    StructuredOutputError,
    build_default_llm_client,
    extract_json_from_text,
)
from src.media import analyze_image_creative, analyze_video_creative
from src.tools import ToolRegistry, get_default_registry
from src.tools.tool_registry import resolve_settings

# Focused read-only / analytics tools exposed to Nemotron 3.5 Lightning during CANDIDATE_GENERATION.
_LLM_INTERPRETATION_TOOL_NAMES: tuple[str, ...] = (
    "calculate_ad_performance",
    "calculate_scope_performance",
    "calculate_creative_performance",
    "calculate_ab_test_performance",
    "calculate_net_value",
    "calculate_ad_contribution",
    "calculate_campaign_costs",
    "calculate_allocation_value",
    "load_video_segment_metrics",
    "validate_test_comparability",
)


class CaseRunResult(BaseModel):
    """Structured result returned by executing the 26-state orchestrator for one case_id."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    case_id: str
    final_state: ExecutionPhase
    status: Literal["COMPLETED", "NEEDS_CLARIFICATION", "FAILED"]
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    unallocated_budget_usd: str = "0"
    decision: dict[str, Any] | None = None
    output_json_str: str = ""
    csv_row: dict[str, str] | None = None
    trace_path: Path | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    validation_result: dict[str, Any] = Field(default_factory=dict)
    validation_failures: list[str] = Field(default_factory=list)
    completed_states: list[ExecutionPhase] = Field(default_factory=list)
    skipped_states: list[dict[str, Any]] = Field(default_factory=list)
    retry_count: int = 0
    tool_iteration_count: int = 0
    tool_calls_count: int = 0
    llm_calls_count: int = 0
    token_usage: dict[str, Any] = Field(default_factory=dict)
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    duration_ms: float = 0.0
    execution_duration_ms: float = 0.0
    dataset_version: str = "unknown"
    model_used: str = ""
    prompt_version: str = "default"
    clarification_reason: str | None = None
    failure_reason: str | None = None
    failure_category: str | None = None


def _load_package_for_case(
    case_id: str,
    *,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> CaseEvidencePackage:
    """Load CaseEvidencePackage (isolated helper for testability)."""
    cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    return build_case_evidence_package_direct(
        case_id,
        dataset_dir=cfg.dataset_dir,
        cache_dir=cfg.cache_dir,
        force_sync=False,
    )


def _resolve_dataset_version(cfg: Settings) -> str:
    """Derive a concise SHA-256 dataset version string from manifest.json."""
    if cfg.manifest_path.is_file():
        digest = hashlib.sha256(cfg.manifest_path.read_bytes()).hexdigest()[:12]
        return f"manifest:{digest}"
    return "manifest:uninitialized"


def _snapshot_token_usage(llm_client: Any) -> dict[str, Any]:
    """Safely extract JSON-serializable usage summary from an LLM client's ledger."""
    ledger = getattr(llm_client, "ledger", None)
    if ledger is None or not hasattr(ledger, "get_summary"):
        return {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cached_input_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_tokens": 0,
            "total_estimated_cost_usd": "0.000000",
        }
    summary = ledger.get_summary()
    return summary.model_dump(mode="json")


def _token_metrics_patch(llm_client: Any, state: OrchestratorState) -> dict[str, Any]:
    """Return updated token_usage, llm_calls_count, reasoning_tokens, cached_input_tokens."""
    if llm_client is None or getattr(llm_client, "ledger", None) is None:
        return {}
    snap = _snapshot_token_usage(llm_client)
    return {
        "token_usage": snap,
        "llm_calls_count": int(snap.get("total_calls", 0)),
        "reasoning_tokens": int(snap.get("total_reasoning_tokens", 0)),
        "cached_input_tokens": int(snap.get("total_cached_input_tokens", 0)),
    }


def _invoke_tool(
    registry: ToolRegistry,
    state: OrchestratorState,
    tool_name: str,
    payload: dict[str, Any],
    *,
    tool_calls_acc: list[dict[str, Any]],
    refs_acc: list[str],
    summary: str = "",
) -> dict[str, Any]:
    """Execute one registered tool with dataset_dir/cache_dir propagation and trace recording."""
    full_payload = dict(payload)
    if state.get("dataset_dir") and "dataset_dir" not in full_payload:
        full_payload["dataset_dir"] = state["dataset_dir"]
    if state.get("cache_dir") and "cache_dir" not in full_payload:
        full_payload["cache_dir"] = state["cache_dir"]

    tool_obj = registry.get(tool_name)
    t0 = time.perf_counter()
    result = registry.invoke(tool_name, full_payload)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    ok = bool(result.get("ok", False))
    src_ids = [str(s) for s in result.get("source_ids", []) if isinstance(s, str) and s.strip()]
    seen = set(refs_acc)
    for sid in src_ids:
        if sid not in seen:
            seen.add(sid)
            refs_acc.append(sid)

    entry: dict[str, Any] = {
        "tool_name": tool_name,
        "category": tool_obj.category,
        "status": "success" if ok else "error",
        "duration_ms": elapsed_ms,
        "source_ids": src_ids,
        "summary": sanitize_text(summary or f"Executed {tool_name}", single_line=True),
    }
    if not ok:
        entry["error"] = sanitize_text(result.get("message") or result.get("error_code"), single_line=True)
    tool_calls_acc.append(entry)
    return result


def _is_missing_critical_financial_input(
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
) -> str | None:
    """Return clarification reason when objective=net_value lacks required unit value inputs."""
    if pkg.request.objective != "net_value":
        return None
    bookable_vars = [v for v in performance.variant_metrics if v.eligible_scope and v.bookable]
    if not bookable_vars:
        return None
    has_unit_val = any(
        ev.unit_value_used_usd is not None and ev.net_unit_value_usd is not None
        for ev in performance.financial_evaluation.variant_evaluations
        if ev.bookable
    )
    if not has_unit_val:
        return (
            f"Objective is 'net_value' for {pkg.case_id} as of {pkg.as_of}, but no effective "
            "per-outcome unit value or signed contribution rule is available."
        )
    return None


def _build_llm_strategy_context(
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
    state: OrchestratorState,
) -> dict[str, Any]:
    """Build compact grounded evidence context for Nemotron 3.5 Lightning (never raw CoT)."""
    variants_summary = [
        {
            "scope_id": v.scope_id,
            "ad_id": v.ad_id,
            "bookable": v.bookable,
            "non_bookable_reasons": v.non_bookable_reasons,
            "effective_max_spend_usd": str(v.effective_max_spend_usd),
            "spend_usd": str(v.total_spend_usd),
            "qualifying_outcomes": v.total_qualifying_outcomes,
            "primary_metric": f"{v.primary_metric_name}={v.primary_metric_value} ({v.primary_status})",
            "secondary_metric": (
                f"{v.secondary_metric_name}={v.secondary_rate_pct}% "
                f"(status={v.secondary_status}, meets_limit={v.secondary_meets_limit})"
            ),
            "net_value_per_dollar": str(v.net_value_per_dollar) if v.net_value_per_dollar is not None else None,
        }
        for v in performance.variant_metrics
    ]
    return {
        "case_id": pkg.case_id,
        "as_of": pkg.as_of,
        "decision_deadline": pkg.request.decision_deadline,
        "budget_usd": str(pkg.request.budget_usd),
        "objective": pkg.request.objective,
        "success_event": pkg.request.success_event,
        "secondary_constraint": (
            f"{pkg.request.secondary_metric} {pkg.request.secondary_operator} "
            f"{pkg.request.secondary_limit_pct}%"
        ),
        "question": pkg.request.raw_question,
        "variants": variants_summary[:25],
        "ab_comparisons": [
            {
                "comparison_id": ab.comparison_id,
                "poolability_status": ab.poolability_status,
                "arms": [
                    {
                        "arm_id": a.arm_id,
                        "cpo_usd": str(a.cost_per_outcome_usd),
                        "secondary_rate_pct": str(a.secondary_rate_pct),
                        "meets_limit": a.secondary_meets_limit,
                    }
                    for a in ab.arms
                ],
            }
            for ab in pkg.ab_comparisons
        ],
        "video_segments": [
            {
                "segment_report_id": s.segment_report_id,
                "ad_id": d.ad_id,
                "timestamp": s.timestamp_label,
                "retention_pct": str(s.retention_pct),
                "cta_clicks": s.cta_clicks,
                "cta_clicks_per_100": str(s.cta_clicks_per_100_playbacks),
            }
            for d in pkg.deliveries
            for s in d.video_segments
        ][:12],
        "image_analyses_count": len(state.get("image_analyses", [])),
        "video_analyses_count": len(state.get("video_analyses", [])),
        "candidate_allocations": state.get("candidate_strategy", {}).get("initial_allocations", []),
    }


def _parse_tool_call_args(raw_args: Any) -> dict[str, Any]:
    """Safely parse dict or JSON-string tool call arguments into a dictionary."""
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        cleaned = raw_args.strip()
        if not cleaned:
            return {}
        try:
            loaded = json.loads(cleaned)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            try:
                extracted = extract_json_from_text(cleaned)
                if isinstance(extracted, dict):
                    return extracted
            except Exception:
                return {}
    return {}


def _run_llm_strategy_loop(
    *,
    llm_client: Any,
    registry: ToolRegistry,
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
    state: OrchestratorState,
    cfg: Settings,
    tool_calls_acc: list[dict[str, Any]],
    refs_acc: list[str],
) -> tuple[dict[str, Any], int]:
    """Run bounded LLM synthesis (tool-calling loop or single-call reasoning-only mode)."""
    prompt_ver = str(state.get("prompt_version") or "default")
    system_prompt = load_prompt_variant(prompt_ver, settings=cfg)
    context = _build_llm_strategy_context(pkg, performance, state)
    target_model = str(state.get("model_used") or cfg.nvidia_main_model)
    effective_mode = str(state.get("mode") or "llm")

    schema_instruction = (
        "Synthesize the verified evidence and return ONLY valid JSON with keys: "
        '{"rationale": string (concise single-line explanation citing verified evidence, no chain-of-thought), '
        '"creative_recommendations": list of {ad_variant_id, element, proposed_change, reference, reason, source_id}, '
        '"comparisons": list of {status, comparison_id, arms, varied, held_fixed, decision_rule or finding}, '
        '"use_proposed_allocations": boolean, '
        '"proposed_allocations": list of {ad_variant_id, scope_id, allocation_usd}}. '
        "Never include <think> tags or unverified numbers."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"{schema_instruction}\n\nVerified Case Context:\n{json.dumps(context, default=str)}",
        },
    ]

    if effective_mode == "llm_reasoning_only":
        resp = llm_client.chat_complete(
            messages,
            model=target_model,
            expect_json=True,
            request_id=pkg.case_id,
        )
        parsed_strategy: dict[str, Any] = {}
        if isinstance(getattr(resp, "parsed_json", None), dict):
            parsed_strategy = dict(resp.parsed_json)
        elif getattr(resp, "content", ""):
            extracted = extract_json_from_text(resp.content)
            if isinstance(extracted, dict):
                parsed_strategy = extracted
        # In reasoning-only mode, allocations remain strictly deterministic via OR-Tools
        parsed_strategy["use_proposed_allocations"] = False
        return sanitize_payload(parsed_strategy), 0

    lc_tools = [
        registry.get(name).as_langchain_tool()
        for name in _LLM_INTERPRETATION_TOOL_NAMES
        if registry.has(name)
    ]
    max_iters = max(1, int(state.get("max_tool_iterations", cfg.langgraph_max_tool_iterations)))
    iterations = 0
    parsed_strategy = {}

    while iterations < max_iters:
        resp = llm_client.chat_with_tools(
            messages,
            lc_tools,
            model=target_model,
            request_id=pkg.case_id,
        )
        tool_calls = list(getattr(resp, "tool_calls", None) or [])
        if not tool_calls:
            break

        iterations += 1
        assistant_tool_calls = []
        tool_messages = []
        for tc in tool_calls:
            tc_name = getattr(tc, "name", None) or (tc.get("name") if isinstance(tc, dict) else "")
            tc_args = getattr(tc, "arguments", None)
            if tc_args is None and isinstance(tc, dict):
                tc_args = tc.get("arguments", tc.get("args", {}))
            tc_id = getattr(tc, "id", None) or (tc.get("id") if isinstance(tc, dict) else f"call_{iterations}")
            args_dict = _parse_tool_call_args(tc_args)
            if "case_id" not in args_dict:
                args_dict["case_id"] = pkg.case_id

            if registry.has(tc_name):
                tool_out = _invoke_tool(
                    registry,
                    state,
                    tc_name,
                    args_dict,
                    tool_calls_acc=tool_calls_acc,
                    refs_acc=refs_acc,
                    summary=f"LLM requested tool {tc_name}",
                )
            else:
                tool_out = {"ok": False, "error": f"Unknown tool: {tc_name}"}

            tc_extra = getattr(tc, "extra_content", None) or (
                tc.get("extra_content") if isinstance(tc, dict) else None
            )
            tc_entry: dict[str, Any] = {
                "id": tc_id,
                "type": "function",
                "function": {"name": tc_name, "arguments": json.dumps(args_dict)},
            }
            if isinstance(tc_extra, dict) and tc_extra:
                tc_entry["extra_content"] = tc_extra
            assistant_tool_calls.append(tc_entry)
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": json.dumps(sanitize_payload(tool_out), default=str)[:4000],
                }
            )
        messages.append({"role": "assistant", "content": "", "tool_calls": assistant_tool_calls})
        messages.extend(tool_messages)
    else:
        resp = llm_client.chat_complete(
            [
                *messages,
                {
                    "role": "user",
                    "content": "Tool iteration budget reached. Return the final JSON synthesis now without calling any tools.",
                },
            ],
            model=target_model,
            expect_json=True,
            request_id=pkg.case_id,
        )

    if isinstance(getattr(resp, "parsed_json", None), dict):
        parsed_strategy = dict(resp.parsed_json)
    elif getattr(resp, "content", ""):
        try:
            extracted = extract_json_from_text(resp.content)
            if isinstance(extracted, dict):
                parsed_strategy = extracted
        except Exception:
            parsed_strategy = {"rationale": sanitize_text(resp.content, single_line=True)}

    return sanitize_payload(parsed_strategy), iterations


def _build_decision_dict(
    *,
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
    allocations_raw: list[dict[str, Any]],
    strategy: dict[str, Any],
    creative_evidence: dict[str, Any],
    status: Literal["COMPLETED", "NEEDS_CLARIFICATION", "FAILED"] = "COMPLETED",
    rationale_override: str | None = None,
) -> dict[str, Any]:
    """Construct a validated Decision dictionary using EvidenceManager builders."""
    allocs = [Allocation.model_validate(a) for a in allocations_raw]
    spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
    unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
    forbidden_ids = extract_forbidden_temporal_source_ids(pkg)
    effective_perf = (
        analyze_ad_and_scope_performance(pkg, planned_rollout_spend_usd=spent)
        if spent > Decimal("0") and performance.financial_evaluation.planned_rollout_spend_usd != spent
        else performance
    )

    mgr = EvidenceManager(case_id=pkg.case_id)
    # Wire creative_analysis and video_segment EvidenceRecords into EvidenceManager
    extra_records: list[EvidenceRecord] = []
    for raw_rec in creative_evidence.get("evidence_records", []):
        if isinstance(raw_rec, dict):
            try:
                extra_records.append(EvidenceRecord.model_validate(raw_rec))
            except ValidationError:
                continue
    for d in pkg.deliveries:
        for seg in d.video_segments:
            if seg.segment_report_id in forbidden_ids:
                continue
            extra_records.append(
                EvidenceRecord(
                    source_id=seg.segment_report_id,
                    record_type="video_segment",
                    detail=(
                        f"Video segment {seg.timestamp_label} ({d.delivery_id}): "
                        f"retention={seg.retention_pct}%, cta_clicks={seg.cta_clicks}."
                    ),
                    reported_on=seg.reported_on,
                    as_of_valid=True,
                    included=True,
                )
            )
    mgr.add_evidence_records(extra_records, forbidden_ids=forbidden_ids)

    decision_metrics = mgr.build_decision_metrics(pkg, effective_perf)
    comparisons = mgr.build_comparisons(
        pkg,
        effective_perf,
        llm_comparisons=strategy.get("comparisons"),
        forbidden_ids=forbidden_ids,
    )
    creative_recs = mgr.build_creative_recommendations(
        pkg,
        creative_evidence=creative_evidence,
        llm_recs=strategy.get("creative_recommendations"),
        forbidden_ids=forbidden_ids,
    )
    evidence_refs = mgr.build_evidence_refs(pkg, allocs, forbidden_ids=forbidden_ids)
    rationale = sanitize_text(
        rationale_override
        or mgr.build_concise_rationale(
            pkg,
            performance,
            allocs,
            llm_rationale=strategy.get("rationale"),
        ),
        single_line=True,
    )
    decision = Decision(
        case_id=pkg.case_id,
        status=status,
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=decision_metrics,
        creative_recommendations=creative_recs,
        comparisons=comparisons,
        evidence_refs=evidence_refs,
        rationale=rationale,
    )
    return decision.model_dump(mode="json")


def build_full_agent_graph(
    *,
    registry: ToolRegistry | None = None,
    llm_client: Any | None = None,
    settings: Settings | None = None,
    mode: Literal["llm", "llm_reasoning_only", "deterministic"] = "llm",
    model: str | None = None,
    prompt_version: str = "default",
    traces_dir: Path | None = None,
):
    """Build and compile the 26-state LangGraph StateGraph orchestrator."""
    reg = registry or get_default_registry()
    base_cfg = settings or resolve_settings()
    if model and model.strip():
        base_cfg = base_cfg.model_copy(update={"nvidia_main_model": model.strip()})
    if traces_dir is not None:
        base_cfg = base_cfg.model_copy(update={"traces_dir": Path(traces_dir)})

    client_lock = threading.Lock()
    run_clients: dict[tuple[str, float], NVIDIANIMClient] = {}

    def _run_key(state: OrchestratorState) -> tuple[str, float]:
        return (
            str(state.get("case_id") or ""),
            float(state.get("started_at_monotonic") or 0.0),
        )

    def _effective_cfg(state: OrchestratorState) -> Settings:
        updates: dict[str, Any] = {}
        raw_ds = state.get("dataset_dir")
        if raw_ds and str(raw_ds).strip():
            ds = Path(str(raw_ds)).resolve()
            if ds != base_cfg.dataset_dir:
                updates.update(
                    {
                        "dataset_dir": ds,
                        "media_dir": ds / "media",
                        "briefs_dir": ds / "campaign_briefs",
                    }
                )
        raw_cd = state.get("cache_dir")
        if raw_cd and str(raw_cd).strip():
            cd = Path(str(raw_cd)).resolve()
            if cd != base_cfg.cache_dir:
                updates.update(
                    {
                        "cache_dir": cd,
                        "normalized_db_path": cd / "normalized.sqlite",
                        "manifest_path": cd / "manifest.json",
                        "audit_log_path": cd / "audit_log.jsonl",
                        "creative_cache_dir": cd / "creative_cache",
                        "traces_dir": Path(traces_dir) if traces_dir is not None else (cd / "traces"),
                    }
                )
        raw_model = state.get("model_used")
        if raw_model and str(raw_model).strip() and str(raw_model).strip() != base_cfg.nvidia_main_model:
            updates["nvidia_main_model"] = str(raw_model).strip()
        raw_iters = state.get("max_tool_iterations")
        if raw_iters is not None:
            updates["langgraph_max_tool_iterations"] = int(raw_iters)
        return base_cfg.model_copy(update=updates) if updates else base_cfg

    def _get_llm(cfg: Settings, state: OrchestratorState) -> Any | None:
        effective_mode = str(state.get("mode") or mode)
        if effective_mode == "deterministic":
            return None
        if llm_client is not None:
            return llm_client
        if cfg.nvidia_api_key.strip() or cfg.gemini_api_key.strip():
            key = _run_key(state)
            with client_lock:
                cached = run_clients.get(key)
                if cached is None:
                    cached = build_default_llm_client(cfg)
                    if cached is None:
                        return None
                    run_clients[key] = cached
                return cached
        return None

    def _load_pkg_and_perf(state: OrchestratorState) -> tuple[CaseEvidencePackage, PerformanceSummary]:
        pkg = _load_package_for_case(
            state["case_id"],
            dataset_dir=state.get("dataset_dir"),
            cache_dir=state.get("cache_dir"),
        )
        perf = analyze_ad_and_scope_performance(pkg)
        return pkg, perf

    # --- Node 1: RECEIVED ---
    def node_received(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        sync_out = _invoke_tool(
            reg,
            state,
            "sync_data_foundation",
            {"force_rebuild": bool(state.get("force_sync", False))},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Incremental Data Foundation sync check",
        )
        dataset_ver = _resolve_dataset_version(cfg)
        return mark_phase_completed(
            state,
            ExecutionPhase.RECEIVED,
            summary=f"Startup sync status={sync_out.get('status')}",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "sync_report": sync_out,
                "dataset_version": dataset_ver,
                "model_used": str(state.get("model_used") or cfg.nvidia_main_model),
                "prompt_version": str(state.get("prompt_version") or prompt_version),
            },
        )

    # --- Node 2: VALIDATING ---
    def node_validating(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        val_out = _invoke_tool(
            reg,
            state,
            "validate_request",
            {"case_id": state["case_id"]},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Validate incoming marketing request",
        )
        if not val_out.get("ok") or not val_out.get("valid"):
            errs = val_out.get("errors") or [val_out.get("message") or "Invalid request"]
            return mark_phase_completed(
                state,
                ExecutionPhase.VALIDATING,
                summary=f"Request validation failed: {errs}",
                extra_updates={
                    "tool_calls": tool_calls,
                    "evidence_references": refs,
                    "failure_reason": "; ".join(str(e) for e in errs),
                    "failure_category": "request_validation_error",
                    "validation_failures": list(state.get("validation_failures", [])) + [str(e) for e in errs],
                },
            )
        parsed_out = _invoke_tool(
            reg,
            state,
            "parse_request",
            {"case_id": state["case_id"]},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Parse canonical MarketingRequest",
        )
        return mark_phase_completed(
            state,
            ExecutionPhase.VALIDATING,
            summary="Request validated and parsed",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "request_data": parsed_out.get("request", {}),
            },
        )

    def _route_after_validating(state: OrchestratorState) -> str:
        return "FAILED" if state.get("failure_reason") else "CONTEXT_LOADING"

    # --- Node 3: CONTEXT_LOADING ---
    def node_context_loading(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        brief_out = _invoke_tool(
            reg,
            state,
            "load_campaign_brief",
            {"case_id": state["case_id"]},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Load campaign brief Markdown",
        )
        _invoke_tool(
            reg,
            state,
            "build_evidence_package",
            {"case_id": state["case_id"], "force_sync": False},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Build CaseEvidencePackage",
        )
        return mark_phase_completed(
            state,
            ExecutionPhase.CONTEXT_LOADING,
            summary="Loaded campaign brief and CaseEvidencePackage",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "campaign_brief": brief_out.get("brief", {}),
            },
        )

    # --- Node 4: RULE_EXTRACTION ---
    def node_rule_extraction(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        q_rules = _invoke_tool(reg, state, "extract_question_rules", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        obj_out = _invoke_tool(reg, state, "extract_campaign_objective", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        met_out = _invoke_tool(reg, state, "extract_metric_requirements", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        fin_out = _invoke_tool(reg, state, "extract_financial_formula", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        tim_out = _invoke_tool(reg, state, "extract_timing_rules", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)

        pkg, perf = _load_pkg_and_perf(state)
        clar_reason = _is_missing_critical_financial_input(pkg, perf)
        return mark_phase_completed(
            state,
            ExecutionPhase.RULE_EXTRACTION,
            summary=f"Extracted objective={obj_out.get('objective')} and constraints",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "question_rules": {
                    "instructions": q_rules.get("instructions", {}),
                    "objective": obj_out,
                    "metrics": met_out,
                    "financial_formula": fin_out,
                    "timing_rules": tim_out,
                },
                "clarification_reason": clar_reason,
            },
        )

    def _route_after_rule_extraction(state: OrchestratorState) -> str:
        return "NEEDS_CLARIFICATION" if state.get("clarification_reason") else "SCOPE_RESOLUTION"

    # --- Node 5: SCOPE_RESOLUTION ---
    def node_scope_resolution(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        _invoke_tool(reg, state, "load_case_scopes", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        collisions = _invoke_tool(reg, state, "detect_scope_collisions", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        elig = _invoke_tool(reg, state, "resolve_scope_eligibility", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        caps = _invoke_tool(reg, state, "resolve_scope_caps", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.SCOPE_RESOLUTION,
            summary=f"Resolved {len(elig.get('eligible_scopes', []))} eligible scopes",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "scopes_data": {
                    "eligible": elig.get("eligible_scopes", []),
                    "ineligible": elig.get("ineligible_scopes", []),
                    "collisions": collisions,
                    "caps": caps.get("scope_caps", []),
                },
            },
        )

    # --- Node 6: DELIVERY_RESOLUTION ---
    def node_delivery_resolution(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        dels = _invoke_tool(reg, state, "load_delivery_records", {"case_id": cid, "include_peer": True}, tool_calls_acc=tool_calls, refs_acc=refs)
        val = _invoke_tool(reg, state, "validate_delivery_records", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        dups = _invoke_tool(reg, state, "resolve_delivery_duplicates", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.DELIVERY_RESOLUTION,
            summary=f"Validated {len(val.get('valid_delivery_ids', []))} deliveries",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "deliveries_data": {"loaded": dels, "validation": val, "duplicates": dups},
            },
        )

    # --- Node 7: REPORT_RESOLUTION ---
    def node_report_resolution(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        _invoke_tool(reg, state, "load_outcome_reports", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        _invoke_tool(reg, state, "load_secondary_reports", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        versions = _invoke_tool(reg, state, "resolve_report_versions", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        reconciled = _invoke_tool(reg, state, "reconcile_outcome_reports", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.REPORT_RESOLUTION,
            summary=f"Reconciled {len(reconciled.get('reconciled', []))} outcome reports",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "reports_data": {"versions": versions, "reconciled": reconciled},
            },
        )

    # --- Node 8: TEMPORAL_VALIDATION ---
    def node_temporal_validation(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        as_of_res = _invoke_tool(reg, state, "filter_reports_as_of", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        eff_res = _invoke_tool(reg, state, "validate_report_effective_dates", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        prov_res = _invoke_tool(reg, state, "resolve_provisional_reports", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        settled_res = _invoke_tool(reg, state, "resolve_settled_reports", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.TEMPORAL_VALIDATION,
            summary=f"Applied as_of={as_of_res.get('as_of')} temporal cutoff",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "temporal_audit": {
                    "as_of_filter": as_of_res,
                    "effective_dates": eff_res,
                    "provisional": prov_res,
                    "settled": settled_res,
                },
            },
        )

    # --- Node 9: METRIC_VALIDATION ---
    def node_metric_validation(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        qual = _invoke_tool(reg, state, "validate_metric_quality", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        agg = _invoke_tool(reg, state, "aggregate_valid_metrics", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.METRIC_VALIDATION,
            summary=f"Aggregated {len(agg.get('variant_summaries', []))} variant summaries",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "metric_quality": {"quality": qual, "aggregated": agg},
            },
        )

    # --- Node 10: AD_RESOLUTION ---
    def node_ad_resolution(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        catalog = _invoke_tool(reg, state, "load_ad_catalog", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        paths = _invoke_tool(reg, state, "resolve_ad_media_paths", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.AD_RESOLUTION,
            summary=f"Resolved {catalog.get('count', 0)} catalog ads",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "ads_data": {"catalog": catalog, "media_paths": paths},
            },
        )

    # --- Node 11: AD_LIMIT_RESOLUTION ---
    def node_ad_limit_resolution(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        _invoke_tool(reg, state, "load_ad_limits", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        eff = _invoke_tool(reg, state, "resolve_effective_ad_limits", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        compat = _invoke_tool(reg, state, "validate_ad_scope_compatibility", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.AD_LIMIT_RESOLUTION,
            summary=f"Resolved {len(eff.get('active_limits', []))} active ad limits",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "ad_limits_data": {"effective": eff, "compatibility": compat},
            },
        )

    # --- Node 12: AB_TEST_ANALYSIS ---
    def node_ab_test_analysis(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        loaded = _invoke_tool(reg, state, "load_ab_tests", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        tests = loaded.get("ab_tests", [])
        settlement = _invoke_tool(reg, state, "evaluate_test_settlement_rules", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)

        if not tests:
            pending = [p for p in state.get("pending_states", []) if p != ExecutionPhase.AB_TEST_ANALYSIS]
            skipped = list(state.get("skipped_states", []))
            reason = "No completed A/B comparisons available by as_of"
            skipped.append({"state": ExecutionPhase.AB_TEST_ANALYSIS.value, "reason": reason})
            transitions = list(state.get("state_transitions", []))
            prev_state = state.get("current_state")
            started = state.get("started_at_monotonic") or time.perf_counter()
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            transitions.append(
                {
                    "from_state": prev_state.value if isinstance(prev_state, ExecutionPhase) else str(prev_state),
                    "to_state": ExecutionPhase.AB_TEST_ANALYSIS.value,
                    "elapsed_ms": elapsed_ms,
                    "summary": f"Skipped AB_TEST_ANALYSIS: {reason}",
                }
            )
            summaries = list(state.get("decision_summaries", []))
            summaries.append("Skipped A/B statistical comparison (none available by as_of); evaluated test slots")
            return {
                "current_state": ExecutionPhase.AB_TEST_ANALYSIS,
                "pending_states": pending,
                "skipped_states": skipped,
                "state_transitions": transitions,
                "decision_summaries": summaries,
                "execution_duration_ms": elapsed_ms,
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "has_ab_tests": False,
                "ab_test_data": {"ab_tests": [], "settlement": settlement},
            }

        _invoke_tool(reg, state, "resolve_ab_test_arms", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        rand = _invoke_tool(reg, state, "validate_randomization", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        comp = _invoke_tool(reg, state, "validate_test_comparability", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        analyzed = _invoke_tool(reg, state, "analyze_ab_test", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        lifts = _invoke_tool(reg, state, "calculate_test_lift", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        conf = _invoke_tool(reg, state, "calculate_test_confidence", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.AB_TEST_ANALYSIS,
            summary=f"Analyzed {len(tests)} A/B comparison(s)",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "has_ab_tests": True,
                "ab_test_data": {
                    "ab_tests": tests,
                    "randomization": rand,
                    "comparability": comp,
                    "analyzed": analyzed,
                    "lifts": lifts,
                    "confidence": conf,
                    "settlement": settlement,
                },
            },
        )

    # --- Node 13: MEDIA_RESOLUTION ---
    def node_media_resolution(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        pkg, _ = _load_pkg_and_perf(state)
        disc = _invoke_tool(reg, state, "discover_media_assets", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)

        case_ad_ids = {d.ad_id for d in pkg.deliveries} | set(pkg.instructions.referenced_ad_ids)
        if not case_ad_ids:
            case_ad_ids = {a.ad_id for a in pkg.campaign_ads}

        active_assets = [
            a
            for a in disc.get("assets", [])
            if a.get("ad_id") in case_ad_ids
            and bool(a.get("exists_on_disk", a.get("exists", False)))
            and bool(a.get("path_safe", False))
        ]
        images = [a for a in active_assets if a.get("media_type") == "image"]
        videos = [a for a in active_assets if a.get("media_type") == "video"]

        pending = list(state.get("pending_states", []))
        skipped = list(state.get("skipped_states", []))
        if not images:
            pending = [p for p in pending if p != ExecutionPhase.IMAGE_ANALYSIS]
            skipped.append(
                {
                    "state": ExecutionPhase.IMAGE_ANALYSIS.value,
                    "reason": "No image creative assets present for case ads",
                }
            )
        if not videos:
            pending = [p for p in pending if p != ExecutionPhase.VIDEO_ANALYSIS]
            skipped.append(
                {
                    "state": ExecutionPhase.VIDEO_ANALYSIS.value,
                    "reason": "No .mp4 video assets present for case ads",
                }
            )

        return mark_phase_completed(
            state,
            ExecutionPhase.MEDIA_RESOLUTION,
            summary=f"Discovered {len(images)} image(s) and {len(videos)} video(s)",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "media_discovery": {
                    "all_assets_count": len(disc.get("assets", [])),
                    "active_images": images,
                    "active_videos": videos,
                    "text_only_ad_ids": disc.get("text_only_ad_ids", []),
                },
                "has_images": bool(images),
                "has_videos": bool(videos),
                "pending_states": pending,
                "skipped_states": skipped,
            },
        )

    def _route_after_media_resolution(state: OrchestratorState) -> str:
        if state.get("has_images"):
            return "IMAGE_ANALYSIS"
        if state.get("has_videos"):
            return "VIDEO_ANALYSIS"
        return "CREATIVE_EVIDENCE_BUILDING"

    # --- Node 14: IMAGE_ANALYSIS (conditional) ---
    def node_image_analysis(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        client = _get_llm(cfg, state)
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        images = list(state.get("media_discovery", {}).get("active_images", []))
        analyses: list[dict[str, Any]] = []

        pkg, _ = _load_pkg_and_perf(state)
        campaign_ctx = {"case_id": pkg.case_id, "objective": pkg.request.objective, "question": pkg.request.raw_question}

        run_vl = client is not None and str(state.get("mode") or mode) == "llm"
        for img in images[:8]:
            path = img.get("norm_path") or img.get("raw_path")
            ad_id = img.get("ad_id") or ""
            _invoke_tool(
                reg,
                state,
                "inspect_image_asset",
                {"media_path": path, "ad_id": ad_id},
                tool_calls_acc=tool_calls,
                refs_acc=refs,
                summary=f"Inspect image metadata for {ad_id}",
            )
            if run_vl:
                t0 = time.perf_counter()
                try:
                    out = analyze_image_creative(
                        path,
                        ad_id=ad_id,
                        campaign_context=campaign_ctx,
                        settings=cfg,
                        llm_client=client,
                        run_ocr=isinstance(client, NVIDIANIMClient) and bool(cfg.nvidia_api_key.strip()),
                        request_id=pkg.case_id,
                    )
                    analyses.append(out.model_dump(mode="json"))
                    tool_calls.append(
                        {
                            "tool_name": "analyze_visual_creative",
                            "category": "media",
                            "status": "success",
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "source_ids": [ad_id] if ad_id else [],
                            "summary": f"VL image analysis for {ad_id} (cache_hit={out.cache_hit})",
                        }
                    )
                except Exception as exc:
                    tool_calls.append(
                        {
                            "tool_name": "analyze_visual_creative",
                            "category": "media",
                            "status": "error",
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "source_ids": [ad_id] if ad_id else [],
                            "summary": f"VL image analysis fallback for {ad_id}",
                            "error": sanitize_text(str(exc), single_line=True),
                        }
                    )

        return mark_phase_completed(
            state,
            ExecutionPhase.IMAGE_ANALYSIS,
            summary=f"Inspected {len(images)} image asset(s), VL analyzed {len(analyses)}",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "image_analyses": analyses,
                **_token_metrics_patch(client, state),
            },
        )

    def _route_after_image_analysis(state: OrchestratorState) -> str:
        return "VIDEO_ANALYSIS" if state.get("has_videos") else "CREATIVE_EVIDENCE_BUILDING"

    # --- Node 15: VIDEO_ANALYSIS (conditional) ---
    def node_video_analysis(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        client = _get_llm(cfg, state)
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        videos = list(state.get("media_discovery", {}).get("active_videos", []))
        analyses: list[dict[str, Any]] = []

        _invoke_tool(
            reg,
            state,
            "load_video_segment_metrics",
            {"case_id": state["case_id"]},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Load video segment retention and CTA click metrics",
        )
        pkg, _ = _load_pkg_and_perf(state)
        campaign_ctx = {"case_id": pkg.case_id, "objective": pkg.request.objective, "question": pkg.request.raw_question}

        run_vl = client is not None and str(state.get("mode") or mode) == "llm"
        for vid in videos[:4]:
            path = vid.get("norm_path") or vid.get("raw_path")
            ad_id = vid.get("ad_id") or ""
            _invoke_tool(
                reg,
                state,
                "inspect_video_asset",
                {"media_path": path, "ad_id": ad_id},
                tool_calls_acc=tool_calls,
                refs_acc=refs,
                summary=f"Inspect video metadata for {ad_id}",
            )
            if run_vl:
                t0 = time.perf_counter()
                try:
                    out = analyze_video_creative(
                        path,
                        ad_id=ad_id,
                        campaign_context=campaign_ctx,
                        settings=cfg,
                        llm_client=client,
                        run_ocr=isinstance(client, NVIDIANIMClient) and bool(cfg.nvidia_api_key.strip()),
                        run_asr=isinstance(client, NVIDIANIMClient) and bool(cfg.nvidia_api_key.strip()),
                        request_id=pkg.case_id,
                    )
                    analyses.append(out.model_dump(mode="json"))
                    tool_calls.append(
                        {
                            "tool_name": "analyze_video_storyboard",
                            "category": "media",
                            "status": "success",
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "source_ids": [ad_id] if ad_id else [],
                            "summary": f"VL video storyboard analysis for {ad_id} (cache_hit={out.cache_hit})",
                        }
                    )
                except Exception as exc:
                    tool_calls.append(
                        {
                            "tool_name": "analyze_video_storyboard",
                            "category": "media",
                            "status": "error",
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "source_ids": [ad_id] if ad_id else [],
                            "summary": f"VL video analysis fallback for {ad_id}",
                            "error": sanitize_text(str(exc), single_line=True),
                        }
                    )

        return mark_phase_completed(
            state,
            ExecutionPhase.VIDEO_ANALYSIS,
            summary=f"Inspected {len(videos)} video asset(s), VL analyzed {len(analyses)}",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "video_analyses": analyses,
                **_token_metrics_patch(client, state),
            },
        )

    # --- Node 16: CREATIVE_EVIDENCE_BUILDING ---
    def node_creative_evidence_building(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        all_analyses = [*state.get("image_analyses", []), *state.get("video_analyses", [])]
        ce_out = _invoke_tool(
            reg,
            state,
            "build_creative_evidence",
            {"case_id": state["case_id"], "creative_analyses": all_analyses},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary=f"Build creative evidence from {len(all_analyses)} VL analyses",
        )
        return mark_phase_completed(
            state,
            ExecutionPhase.CREATIVE_EVIDENCE_BUILDING,
            summary="Built grounded creative evidence package",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "creative_evidence": ce_out,
            },
        )

    # --- Node 17: PERFORMANCE_ANALYSIS ---
    def node_performance_analysis(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        m_stats = _invoke_tool(reg, state, "calculate_metric_statistics", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        conv = _invoke_tool(reg, state, "calculate_conversion_rates", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        ad_perf = _invoke_tool(reg, state, "calculate_ad_performance", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        scope_perf = _invoke_tool(reg, state, "calculate_scope_performance", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        cr_perf = _invoke_tool(reg, state, "calculate_creative_performance", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        ab_perf = _invoke_tool(reg, state, "calculate_ab_test_performance", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        return mark_phase_completed(
            state,
            ExecutionPhase.PERFORMANCE_ANALYSIS,
            summary=f"Analyzed {len(ad_perf.get('ad_performance', []))} variant performance records",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "performance_summary": {
                    "metric_statistics": m_stats,
                    "conversion_rates": conv,
                    "ad_performance": ad_perf,
                    "scope_performance": scope_perf,
                    "creative_performance": cr_perf,
                    "ab_test_performance": ab_perf,
                },
            },
        )

    # --- Node 18: FINANCIAL_CALCULATION ---
    def node_financial_calculation(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        costs = _invoke_tool(reg, state, "calculate_campaign_costs", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        net_val = _invoke_tool(reg, state, "calculate_net_value", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        ad_contrib = _invoke_tool(reg, state, "calculate_ad_contribution", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)
        res_price = _invoke_tool(reg, state, "calculate_reservation_price", {"case_id": cid}, tool_calls_acc=tool_calls, refs_acc=refs)

        pkg, perf = _load_pkg_and_perf(state)
        clar_reason = state.get("clarification_reason") or _is_missing_critical_financial_input(pkg, perf)
        return mark_phase_completed(
            state,
            ExecutionPhase.FINANCIAL_CALCULATION,
            summary="Computed deterministic financial evaluations",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "financial_summary": {
                    "campaign_costs": costs,
                    "net_value": net_val,
                    "ad_contribution": ad_contrib,
                    "reservation_price": res_price,
                },
                "clarification_reason": clar_reason,
            },
        )

    def _route_after_financial(state: OrchestratorState) -> str:
        return "NEEDS_CLARIFICATION" if state.get("clarification_reason") else "CANDIDATE_GENERATION"

    # --- Node 19: CANDIDATE_GENERATION ---
    def node_candidate_generation(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        client = _get_llm(cfg, state)
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cand_out = _invoke_tool(
            reg,
            state,
            "generate_candidate_allocation",
            {"case_id": state["case_id"]},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Generate deterministic OR-Tools candidate screening",
        )
        strategy: dict[str, Any] = {
            "initial_allocations": cand_out.get("candidate_allocations", []),
            "fundable_variants": cand_out.get("fundable_variants", []),
            "excluded_variants": cand_out.get("excluded_variants", []),
            "use_proposed_allocations": False,
        }
        tool_iters = int(state.get("tool_iteration_count", 0))
        if client is not None:
            pkg, perf = _load_pkg_and_perf(state)
            try:
                llm_strategy, used_iters = _run_llm_strategy_loop(
                    llm_client=client,
                    registry=reg,
                    pkg=pkg,
                    performance=perf,
                    state={**state, "candidate_strategy": strategy},
                    cfg=cfg,
                    tool_calls_acc=tool_calls,
                    refs_acc=refs,
                )
                tool_iters += used_iters
                strategy.update(llm_strategy)
            except Exception as exc:
                if isinstance(exc, StructuredOutputError):
                    fail_cat = "structured_output_error"
                elif isinstance(exc, LLMClientError):
                    fail_cat = "llm_client_error"
                else:
                    fail_cat = "llm_execution_error"
                safe_err = sanitize_text(str(exc) or type(exc).__name__, single_line=True)
                return mark_phase_completed(
                    state,
                    ExecutionPhase.CANDIDATE_GENERATION,
                    summary=f"LLM synthesis failed ({fail_cat}): {safe_err}",
                    extra_updates={
                        "tool_calls": tool_calls,
                        "evidence_references": refs,
                        "candidate_strategy": strategy,
                        "tool_iteration_count": tool_iters,
                        "failure_reason": safe_err,
                        "failure_category": fail_cat,
                        "validation_failures": list(state.get("validation_failures", [])) + [safe_err],
                        **_token_metrics_patch(client, state),
                    },
                )

        return mark_phase_completed(
            state,
            ExecutionPhase.CANDIDATE_GENERATION,
            summary=f"Generated candidate strategy (tool_iterations={tool_iters})",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "candidate_strategy": strategy,
                "tool_iteration_count": tool_iters,
                **_token_metrics_patch(client, state),
            },
        )

    def _route_after_candidate_generation(state: OrchestratorState) -> str:
        return "FAILED" if state.get("failure_reason") else "ALLOCATION_OPTIMIZATION"

    # --- Node 20: ALLOCATION_OPTIMIZATION ---
    def node_allocation_optimization(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        opt_out = _invoke_tool(
            reg,
            state,
            "optimize_allocation",
            {"case_id": cid},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Solve exact constrained OR-Tools allocation",
        )
        strategy = dict(state.get("candidate_strategy", {}))
        use_proposed = bool(strategy.get("use_proposed_allocations")) and bool(
            strategy.get("proposed_allocations")
        )
        fallback_allocs = list(opt_out.get("allocations", []))
        chosen_allocs = fallback_allocs
        diagnostic_note: str | None = None
        pkg, perf = _load_pkg_and_perf(state)
        if use_proposed:
            raw_proposed = strategy["proposed_allocations"]
            try:
                if not isinstance(raw_proposed, list):
                    raise TypeError("proposed_allocations must be a list")
                proposed_objs = [Allocation.model_validate(item) for item in raw_proposed]
                fallback_objs = [Allocation.model_validate(item) for item in fallback_allocs]
                probe_decision = _build_decision_dict(
                    pkg=pkg,
                    performance=perf,
                    allocations_raw=raw_proposed,
                    strategy=strategy,
                    creative_evidence=state.get("creative_evidence", {}),
                )
                probe_val = DecisionValidator().validate(
                    Decision.model_validate(probe_decision), pkg, perf
                )
                if probe_val.valid and fallback_objs:
                    prop_obj_val = compute_allocation_objective_value(proposed_objs, pkg, perf)
                    opt_obj_val = compute_allocation_objective_value(fallback_objs, pkg, perf)
                    if prop_obj_val + Decimal("0.0001") < opt_obj_val:
                        chosen_allocs = fallback_allocs
                        diagnostic_note = (
                            "LLM candidate was strictly suboptimal vs deterministic OR-Tools optimum; "
                            "upgraded to OR-Tools optimal allocation."
                        )
                    else:
                        chosen_allocs = list(raw_proposed)
                else:
                    chosen_allocs = list(raw_proposed)
            except (ValidationError, TypeError, ValueError) as exc:
                diagnostic_note = sanitize_text(
                    f"Malformed LLM proposed_allocations fell back to deterministic OR-Tools solution: {exc}",
                    single_line=True,
                )
                strategy["malformed_proposed_allocations_warning"] = diagnostic_note
                chosen_allocs = fallback_allocs

        _invoke_tool(
            reg,
            state,
            "calculate_allocation_value",
            {"case_id": cid, "allocations": chosen_allocs},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Evaluate projected outcomes and net value of chosen allocation",
        )
        decision_draft = _build_decision_dict(
            pkg=pkg,
            performance=perf,
            allocations_raw=chosen_allocs,
            strategy=strategy,
            creative_evidence=state.get("creative_evidence", {}),
        )
        summary_msg = f"Prepared {len(chosen_allocs)} allocation leg(s)"
        if diagnostic_note:
            summary_msg = f"{summary_msg}; {diagnostic_note}"
        return mark_phase_completed(
            state,
            ExecutionPhase.ALLOCATION_OPTIMIZATION,
            summary=summary_msg,
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "candidate_strategy": strategy,
                "optimized_allocations": chosen_allocs,
                "decision_draft": decision_draft,
            },
        )

    # --- Node 21: DECISION_VALIDATION ---
    def node_decision_validation(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        draft = state.get("decision_draft", {})
        val_out = _invoke_tool(
            reg,
            state,
            "validate_allocation",
            {"case_id": cid, "decision": draft},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Run 6-gate DecisionValidator",
        )
        validation = dict(val_out.get("validation") or {})
        if not val_out.get("ok"):
            validation = {
                "valid": False,
                "gate_results": {},
                "errors": [val_out.get("message") or "validate_allocation tool error"],
                "warnings": [],
                "checked_source_ids": [],
                "repaired": False,
            }
        # Preserve repaired=True flag if repair already executed
        if int(state.get("retry_count", 0)) > 0 and validation.get("valid"):
            validation["repaired"] = True

        failures = list(state.get("validation_failures", []))
        if not validation.get("valid"):
            failures.extend(str(e) for e in validation.get("errors", []))

        return mark_phase_completed(
            state,
            ExecutionPhase.DECISION_VALIDATION,
            summary=f"Validation valid={validation.get('valid')}, errors={len(validation.get('errors', []))}",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "validation_result": validation,
                "validation_failures": failures,
            },
        )

    def _route_after_validation(state: OrchestratorState) -> str:
        val = state.get("validation_result", {})
        if val.get("valid"):
            return "OUTPUT_FORMATTING"
        if int(state.get("retry_count", 0)) < int(state.get("max_retries", 3)):
            return "REPAIR"
        return "FAILED"

    # --- Node 22: REPAIR ---
    def node_repair(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        retry_num = int(state.get("retry_count", 0)) + 1
        rep_out = _invoke_tool(
            reg,
            state,
            "repair_allocation",
            {"case_id": cid, "decision": state.get("decision_draft", {})},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary=f"Repair invalid decision (attempt {retry_num})",
        )
        repaired_dec = rep_out.get("decision") or state.get("decision_draft", {})
        repaired_allocs = rep_out.get("allocations", [])
        return mark_phase_completed(
            state,
            ExecutionPhase.REPAIR,
            summary=f"Repaired decision on attempt {retry_num}",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "retry_count": retry_num,
                "optimized_allocations": repaired_allocs,
                "decision_draft": repaired_dec,
            },
        )

    # --- Node 23: OUTPUT_FORMATTING ---
    def node_output_formatting(state: OrchestratorState) -> dict[str, Any]:
        tool_calls = list(state.get("tool_calls", []))
        refs = list(state.get("evidence_references", []))
        cid = state["case_id"]
        draft = state.get("decision_draft", {})
        fmt_out = _invoke_tool(
            reg,
            state,
            "format_final_response",
            {"case_id": cid, "decision": draft},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Format strict 8-column output.csv row",
        )
        row = fmt_out.get("row", {})
        schema_out = _invoke_tool(
            reg,
            state,
            "validate_output_schema",
            {"case_id": cid, "row": row},
            tool_calls_acc=tool_calls,
            refs_acc=refs,
            summary="Validate output schema compliance",
        )
        if not schema_out.get("valid"):
            errs = [str(e) for e in schema_out.get("errors", [])]
            return mark_phase_completed(
                state,
                ExecutionPhase.OUTPUT_FORMATTING,
                summary=f"Output schema validation failed: {errs}",
                extra_updates={
                    "tool_calls": tool_calls,
                    "evidence_references": refs,
                    "output_row": None,
                    "failure_reason": "; ".join(errs),
                    "failure_category": "output_schema_error",
                    "validation_failures": list(state.get("validation_failures", [])) + errs,
                },
            )
        return mark_phase_completed(
            state,
            ExecutionPhase.OUTPUT_FORMATTING,
            summary="Formatted and schema-validated output row",
            extra_updates={
                "tool_calls": tool_calls,
                "evidence_references": refs,
                "output_row": row,
                "decision_draft": fmt_out.get("decision", draft),
            },
        )

    def _route_after_formatting(state: OrchestratorState) -> str:
        return "FAILED" if state.get("failure_reason") else "COMPLETED"

    # --- Terminal Helpers ---
    def _finalize_trace(cfg: Settings, final_patch_state: OrchestratorState) -> str:
        key = _run_key(final_patch_state)
        with client_lock:
            run_clients.pop(key, None)
        t_dir = traces_dir or cfg.traces_dir
        tm = TraceManager(t_dir)
        trace_file = tm.write_case_trace(final_patch_state)
        return str(trace_file)

    # --- Node 24: COMPLETED ---
    def node_completed(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        patch = mark_phase_completed(
            state,
            ExecutionPhase.COMPLETED,
            summary="Case completed and validated",
        )
        merged = {**state, **patch}
        trace_path = _finalize_trace(cfg, merged)  # type: ignore[arg-type]
        patch["trace_path"] = trace_path
        return patch

    # --- Node 25: FAILED ---
    def node_failed(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        reason = state.get("failure_reason") or "; ".join(state.get("validation_failures", [])[-3:]) or "Execution failed"
        fail_cat = state.get("failure_category") or (
            "validation_exhausted" if state.get("validation_failures") else "execution_failed"
        )
        patch = mark_phase_completed(
            state,
            ExecutionPhase.FAILED,
            summary=f"Case failed: {reason}",
            extra_updates={"failure_reason": reason, "failure_category": fail_cat},
        )
        merged = {**state, **patch}
        trace_path = _finalize_trace(cfg, merged)  # type: ignore[arg-type]
        patch["trace_path"] = trace_path
        return patch

    # --- Node 26: NEEDS_CLARIFICATION ---
    def node_needs_clarification(state: OrchestratorState) -> dict[str, Any]:
        cfg = _effective_cfg(state)
        reason = state.get("clarification_reason") or "Critical financial or campaign input unresolved."
        pkg, perf = _load_pkg_and_perf(state)
        unresolved_dec = _build_decision_dict(
            pkg=pkg,
            performance=perf,
            allocations_raw=[],
            strategy={},
            creative_evidence={},
            status="NEEDS_CLARIFICATION",
            rationale_override=f"NEEDS_CLARIFICATION: {reason}",
        )
        row = format_challenge_row(Decision.model_validate(unresolved_dec))
        patch = mark_phase_completed(
            state,
            ExecutionPhase.NEEDS_CLARIFICATION,
            summary=f"Stopped cleanly for clarification: {reason}",
            extra_updates={
                "clarification_reason": reason,
                "optimized_allocations": [],
                "decision_draft": unresolved_dec,
                "output_row": row,
            },
        )
        merged = {**state, **patch}
        trace_path = _finalize_trace(cfg, merged)  # type: ignore[arg-type]
        patch["trace_path"] = trace_path
        return patch

    # --- Wire 26-State StateGraph ---
    graph = StateGraph(OrchestratorState)
    graph.add_node(ExecutionPhase.RECEIVED.value, node_received)
    graph.add_node(ExecutionPhase.VALIDATING.value, node_validating)
    graph.add_node(ExecutionPhase.CONTEXT_LOADING.value, node_context_loading)
    graph.add_node(ExecutionPhase.RULE_EXTRACTION.value, node_rule_extraction)
    graph.add_node(ExecutionPhase.SCOPE_RESOLUTION.value, node_scope_resolution)
    graph.add_node(ExecutionPhase.DELIVERY_RESOLUTION.value, node_delivery_resolution)
    graph.add_node(ExecutionPhase.REPORT_RESOLUTION.value, node_report_resolution)
    graph.add_node(ExecutionPhase.TEMPORAL_VALIDATION.value, node_temporal_validation)
    graph.add_node(ExecutionPhase.METRIC_VALIDATION.value, node_metric_validation)
    graph.add_node(ExecutionPhase.AD_RESOLUTION.value, node_ad_resolution)
    graph.add_node(ExecutionPhase.AD_LIMIT_RESOLUTION.value, node_ad_limit_resolution)
    graph.add_node(ExecutionPhase.AB_TEST_ANALYSIS.value, node_ab_test_analysis)
    graph.add_node(ExecutionPhase.MEDIA_RESOLUTION.value, node_media_resolution)
    graph.add_node(ExecutionPhase.IMAGE_ANALYSIS.value, node_image_analysis)
    graph.add_node(ExecutionPhase.VIDEO_ANALYSIS.value, node_video_analysis)
    graph.add_node(ExecutionPhase.CREATIVE_EVIDENCE_BUILDING.value, node_creative_evidence_building)
    graph.add_node(ExecutionPhase.PERFORMANCE_ANALYSIS.value, node_performance_analysis)
    graph.add_node(ExecutionPhase.FINANCIAL_CALCULATION.value, node_financial_calculation)
    graph.add_node(ExecutionPhase.CANDIDATE_GENERATION.value, node_candidate_generation)
    graph.add_node(ExecutionPhase.ALLOCATION_OPTIMIZATION.value, node_allocation_optimization)
    graph.add_node(ExecutionPhase.DECISION_VALIDATION.value, node_decision_validation)
    graph.add_node(ExecutionPhase.REPAIR.value, node_repair)
    graph.add_node(ExecutionPhase.OUTPUT_FORMATTING.value, node_output_formatting)
    graph.add_node(ExecutionPhase.COMPLETED.value, node_completed)
    graph.add_node(ExecutionPhase.FAILED.value, node_failed)
    graph.add_node(ExecutionPhase.NEEDS_CLARIFICATION.value, node_needs_clarification)

    graph.add_edge(START, ExecutionPhase.RECEIVED.value)
    graph.add_edge(ExecutionPhase.RECEIVED.value, ExecutionPhase.VALIDATING.value)
    graph.add_conditional_edges(
        ExecutionPhase.VALIDATING.value,
        _route_after_validating,
        {
            "CONTEXT_LOADING": ExecutionPhase.CONTEXT_LOADING.value,
            "FAILED": ExecutionPhase.FAILED.value,
        },
    )
    graph.add_edge(ExecutionPhase.CONTEXT_LOADING.value, ExecutionPhase.RULE_EXTRACTION.value)
    graph.add_conditional_edges(
        ExecutionPhase.RULE_EXTRACTION.value,
        _route_after_rule_extraction,
        {
            "SCOPE_RESOLUTION": ExecutionPhase.SCOPE_RESOLUTION.value,
            "NEEDS_CLARIFICATION": ExecutionPhase.NEEDS_CLARIFICATION.value,
        },
    )
    graph.add_edge(ExecutionPhase.SCOPE_RESOLUTION.value, ExecutionPhase.DELIVERY_RESOLUTION.value)
    graph.add_edge(ExecutionPhase.DELIVERY_RESOLUTION.value, ExecutionPhase.REPORT_RESOLUTION.value)
    graph.add_edge(ExecutionPhase.REPORT_RESOLUTION.value, ExecutionPhase.TEMPORAL_VALIDATION.value)
    graph.add_edge(ExecutionPhase.TEMPORAL_VALIDATION.value, ExecutionPhase.METRIC_VALIDATION.value)
    graph.add_edge(ExecutionPhase.METRIC_VALIDATION.value, ExecutionPhase.AD_RESOLUTION.value)
    graph.add_edge(ExecutionPhase.AD_RESOLUTION.value, ExecutionPhase.AD_LIMIT_RESOLUTION.value)
    graph.add_edge(ExecutionPhase.AD_LIMIT_RESOLUTION.value, ExecutionPhase.AB_TEST_ANALYSIS.value)
    graph.add_edge(ExecutionPhase.AB_TEST_ANALYSIS.value, ExecutionPhase.MEDIA_RESOLUTION.value)
    graph.add_conditional_edges(
        ExecutionPhase.MEDIA_RESOLUTION.value,
        _route_after_media_resolution,
        {
            "IMAGE_ANALYSIS": ExecutionPhase.IMAGE_ANALYSIS.value,
            "VIDEO_ANALYSIS": ExecutionPhase.VIDEO_ANALYSIS.value,
            "CREATIVE_EVIDENCE_BUILDING": ExecutionPhase.CREATIVE_EVIDENCE_BUILDING.value,
        },
    )
    graph.add_conditional_edges(
        ExecutionPhase.IMAGE_ANALYSIS.value,
        _route_after_image_analysis,
        {
            "VIDEO_ANALYSIS": ExecutionPhase.VIDEO_ANALYSIS.value,
            "CREATIVE_EVIDENCE_BUILDING": ExecutionPhase.CREATIVE_EVIDENCE_BUILDING.value,
        },
    )
    graph.add_edge(ExecutionPhase.VIDEO_ANALYSIS.value, ExecutionPhase.CREATIVE_EVIDENCE_BUILDING.value)
    graph.add_edge(ExecutionPhase.CREATIVE_EVIDENCE_BUILDING.value, ExecutionPhase.PERFORMANCE_ANALYSIS.value)
    graph.add_edge(ExecutionPhase.PERFORMANCE_ANALYSIS.value, ExecutionPhase.FINANCIAL_CALCULATION.value)
    graph.add_conditional_edges(
        ExecutionPhase.FINANCIAL_CALCULATION.value,
        _route_after_financial,
        {
            "CANDIDATE_GENERATION": ExecutionPhase.CANDIDATE_GENERATION.value,
            "NEEDS_CLARIFICATION": ExecutionPhase.NEEDS_CLARIFICATION.value,
        },
    )
    graph.add_conditional_edges(
        ExecutionPhase.CANDIDATE_GENERATION.value,
        _route_after_candidate_generation,
        {
            "ALLOCATION_OPTIMIZATION": ExecutionPhase.ALLOCATION_OPTIMIZATION.value,
            "FAILED": ExecutionPhase.FAILED.value,
        },
    )
    graph.add_edge(ExecutionPhase.ALLOCATION_OPTIMIZATION.value, ExecutionPhase.DECISION_VALIDATION.value)
    graph.add_conditional_edges(
        ExecutionPhase.DECISION_VALIDATION.value,
        _route_after_validation,
        {
            "OUTPUT_FORMATTING": ExecutionPhase.OUTPUT_FORMATTING.value,
            "REPAIR": ExecutionPhase.REPAIR.value,
            "FAILED": ExecutionPhase.FAILED.value,
        },
    )
    graph.add_edge(ExecutionPhase.REPAIR.value, ExecutionPhase.DECISION_VALIDATION.value)
    graph.add_conditional_edges(
        ExecutionPhase.OUTPUT_FORMATTING.value,
        _route_after_formatting,
        {
            "COMPLETED": ExecutionPhase.COMPLETED.value,
            "FAILED": ExecutionPhase.FAILED.value,
        },
    )
    graph.add_edge(ExecutionPhase.COMPLETED.value, END)
    graph.add_edge(ExecutionPhase.FAILED.value, END)
    graph.add_edge(ExecutionPhase.NEEDS_CLARIFICATION.value, END)

    return graph.compile()
