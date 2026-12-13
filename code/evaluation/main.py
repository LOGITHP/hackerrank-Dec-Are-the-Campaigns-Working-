"""3-Layer Whole-Agent Evaluator, Efficiency Aggregator, and Markdown Report Generators."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_foundation.evidence_builder import build_case_evidence_package_direct  # noqa: E402
from data_foundation.models import CaseEvidencePackage  # noqa: E402
from data_foundation.normalizer import to_decimal  # noqa: E402
from data_foundation.tools import sync_data_foundation_tool  # noqa: E402
from src.agent.evidence_manager import sanitize_text  # noqa: E402
from src.agent.orchestrator import CaseRunResult  # noqa: E402
from src.agent.trace_manager import TraceManager  # noqa: E402
from src.analytics import PerformanceSummary, analyze_ad_and_scope_performance  # noqa: E402
from src.analytics.metric_calculator import round_decimal  # noqa: E402
from src.data.canonical_models import Allocation, Decision, EvidenceRecord  # noqa: E402
from src.decision import (  # noqa: E402
    OUTPUT_CSV_COLUMNS,
    DecisionValidator,
    optimize_campaign_allocation,
)
from src.decision.optimizer import _variant_efficiency_rate  # noqa: E402
from src.decision.validator import (  # noqa: E402
    extract_forbidden_temporal_source_ids,
    find_matching_fixed_option_subset,
)
from src.llm.llm_client import (  # noqa: E402
    DEFAULT_FALLBACK_PRICING,
    DEFAULT_MODEL_PRICING,
    NVIDIANIMClient,
    TokenUsageLedger,
    UsageSummary,
    extract_json_from_text,
)
from src.llm.retry_handler import redact_secrets  # noqa: E402
from src.tools.decision_tools import _validate_decision_metrics_rows  # noqa: E402
from src.tools.tool_registry import resolve_settings  # noqa: E402

_CORE_REQUIRED_TOOLS: frozenset[str] = frozenset(
    {
        "validate_request",
        "load_campaign_brief",
        "load_case_scopes",
        "load_delivery_records",
        "filter_reports_as_of",
        "optimize_allocation",
        "validate_allocation",
    }
)

_CASE_ID_RE = re.compile(r"^case_\d+$")

_PROVIDER_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("gemini-", "Google Gemini API"),
    ("gemma-", "Google Gemini API"),
    ("models/gemini-", "Google Gemini API"),
    ("nvidia/", "NVIDIA NIM"),
    ("thinkingmachines/", "NVIDIA NIM / ThinkingMachines"),
    ("minimaxai/", "NVIDIA NIM / MiniMax"),
    ("baidu/", "NVIDIA NIM / Baidu"),
)


class CaseLayer1Result(BaseModel):
    """Layer 1 Challenge Benchmark checks for one case."""

    output_valid: bool
    schema_errors: list[str] = Field(default_factory=list)
    constraint_violations: int = 0
    constraint_errors: list[str] = Field(default_factory=list)
    constraint_compliance: float = 0.0
    decision_correct: bool = False
    decision_errors: list[str] = Field(default_factory=list)
    calculation_accuracy: float = 0.0
    calculation_errors: list[str] = Field(default_factory=list)
    challenge_score: float = 0.0
    matched_reference_source: Literal["sample_output", "oracle_baseline"] = "oracle_baseline"


class CaseLayer2Result(BaseModel):
    """Layer 2 Agent Evaluation checks (deterministic primary + optional LLM judge)."""

    evidence_correctness: bool = True
    evidence_errors: list[str] = Field(default_factory=list)
    trace_available: bool = False
    tool_selection_accuracy: float = 1.0
    tool_argument_accuracy: float = 1.0
    tool_efficiency: float = 1.0
    tool_errors: list[str] = Field(default_factory=list)
    hallucination_rate: float = 0.0
    hallucination_errors: list[str] = Field(default_factory=list)
    step_count: int = 0
    retry_count: int = 0
    repaired: bool = False
    evidence_verdict: Literal["PASS", "FAIL"] = "PASS"
    reasoning_verdict: Literal["PASS", "FAIL"] = "PASS"
    decision_verdict: Literal["PASS", "FAIL"] = "PASS"
    overall_verdict: Literal["PASS", "FAIL"] = "PASS"
    llm_judge_score: float | None = None
    llm_judge_notes: str | None = None


class PerRequestEvalRecord(BaseModel):
    """Unified per-request evaluation & efficiency record across Layers 1, 2, and 3."""

    request_id: str
    case_id: str
    model: str = "deterministic"
    prompt_version: str = "default"
    success: bool
    decision_correct: bool
    output_valid: bool
    constraint_violations: int
    tool_calls: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    retry_count: int = 0
    failure_category: str | None = None
    status: str = "COMPLETED"
    evidence_verdict: Literal["PASS", "FAIL"] = "PASS"
    reasoning_verdict: Literal["PASS", "FAIL"] = "PASS"
    decision_verdict: Literal["PASS", "FAIL"] = "PASS"
    overall_verdict: Literal["PASS", "FAIL"] = "PASS"
    verdict_reason: str = ""
    relevant_steps: list[str] = Field(default_factory=list)
    layer1: CaseLayer1Result
    layer2: CaseLayer2Result


class Layer3AggregateMetrics(BaseModel):
    """Layer 3 Efficiency Benchmark aggregates computed strictly from actual API usage metadata."""

    total_requests: int = 0
    successful_requests: int = 0
    successful_decisions: int = 0
    total_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_tokens: int = 0
    total_api_cost_usd: float = 0.0
    avg_cost_per_request_usd: float = 0.0
    avg_latency_seconds: float = 0.0
    avg_tokens_per_successful_request: float = 0.0
    success_per_1k_tokens: float = 0.0
    cost_per_successful_decision: float = 0.0
    cost_normalized_challenge_performance: float = 0.0
    token_cost_ratio: float = 0.0
    efficiency_score: float = 0.0
    efficiency_formula_note: str = (
        "Proposed internal metric: efficiency_score = (accuracy * constraint_compliance) / token_cost_ratio, "
        "where token_cost_ratio = (total_tokens / max(total_requests, 1)) / 1000.0 (0.0 when 0 LLM tokens used)."
    )


def _infer_provider(model_id: str) -> str:
    cleaned = model_id.strip().lower()
    if not cleaned or cleaned in {"deterministic", "deterministic-python-ortools"}:
        return "Local Python (Deterministic)"
    for prefix, provider in _PROVIDER_PREFIX_MAP:
        if cleaned.startswith(prefix):
            return provider
    return "NVIDIA NIM"


def _load_csv_rows_by_case(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def _collect_valid_source_ids(pkg: CaseEvidencePackage) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return (valid_source_ids, ineligible_or_peer_scopes, known_scopes, known_ads)."""
    valid: set[str] = {pkg.case_id, pkg.request.campaign_id}
    if pkg.campaign_brief and pkg.campaign_brief.brief_file:
        valid.add(pkg.campaign_brief.brief_file)

    ineligible_or_peer: set[str] = set()
    known_scopes: set[str] = set()
    known_ads: set[str] = {a.ad_id for a in pkg.campaign_ads}

    for sc in pkg.eligible_scopes:
        valid.add(sc.scope_id)
        known_scopes.add(sc.scope_id)
        if sc.eligible is False:
            ineligible_or_peer.add(sc.scope_id)
    for sc in (*pkg.ineligible_scopes, *pkg.peer_scopes):
        valid.add(sc.scope_id)
        known_scopes.add(sc.scope_id)
        ineligible_or_peer.add(sc.scope_id)

    for d in (*pkg.deliveries, *pkg.peer_deliveries):
        valid.add(d.delivery_id)
        valid.add(d.ad_id)
        valid.add(d.scope_id)
        known_scopes.add(d.scope_id)
        known_ads.add(d.ad_id)
        for o in (d.target_outcome, *d.funnel_snapshots, *d.other_outcome_snapshots):
            if o is not None:
                valid.add(o.report_id)
                valid.update(o.superseded_report_ids)
        for s in (d.target_secondary, *d.other_secondary_snapshots):
            if s is not None:
                valid.add(s.report_id)
                valid.update(s.superseded_report_ids)
        for seg in d.video_segments:
            valid.add(seg.segment_report_id)
        if d.active_ad_limit is not None:
            valid.add(d.active_ad_limit.limit_id)
        for up in d.upcoming_ad_limits:
            valid.add(up.limit_id)

    for ab in pkg.ab_comparisons:
        valid.add(ab.comparison_id)
        for arm in ab.arms:
            valid.add(arm.arm_id)

    valid.update(pkg.evidence_refs_index.keys())
    return valid, ineligible_or_peer, known_scopes, known_ads


def _collect_extra_forbidden_ids(pkg: CaseEvidencePackage) -> set[str]:
    """Combine validator temporal forbidden IDs with any future-dated records in pkg."""
    forbidden = extract_forbidden_temporal_source_ids(pkg)
    for d in (*pkg.deliveries, *pkg.peer_deliveries):
        for o in (d.target_outcome, *d.funnel_snapshots, *d.other_outcome_snapshots):
            if o is not None and o.reported_on > pkg.as_of:
                forbidden.add(o.report_id)
        for s in (d.target_secondary, *d.other_secondary_snapshots):
            if s is not None and s.reported_on > pkg.as_of:
                forbidden.add(s.report_id)
        if d.active_ad_limit is not None:
            if d.active_ad_limit.reported_on > pkg.as_of or d.active_ad_limit.effective_on > pkg.as_of:
                forbidden.add(d.active_ad_limit.limit_id)
        for up in d.upcoming_ad_limits:
            forbidden.add(up.limit_id)
        for seg in d.video_segments:
            if seg.reported_on > pkg.as_of:
                forbidden.add(seg.segment_report_id)
    return forbidden


def _parse_and_validate_row_schema(
    row: Mapping[str, str],
    fieldnames: Sequence[str] | None = None,
) -> tuple[bool, list[str], dict[str, list[Any]]]:
    """Validate CSV header, compact single-line JSON arrays, null vs 0 rules, and evidence_refs shape."""
    errors: list[str] = []
    if fieldnames is not None and tuple(fieldnames) != OUTPUT_CSV_COLUMNS:
        errors.append(f"CSV header {tuple(fieldnames)} != {OUTPUT_CSV_COLUMNS}.")
    elif tuple(row.keys()) != OUTPUT_CSV_COLUMNS:
        missing = [c for c in OUTPUT_CSV_COLUMNS if c not in row]
        if missing:
            errors.append(f"Row missing columns: {missing}.")

    cid = str(row.get("case_id") or "").strip()
    if not cid:
        errors.append("Gate 6: empty case_id.")

    raw_unalloc = row.get("unallocated_budget_usd")
    try:
        unalloc_dec = to_decimal(raw_unalloc, field_name="unallocated_budget_usd")
        if unalloc_dec is None or unalloc_dec < Decimal("0"):
            errors.append("Gate 6: unallocated_budget_usd must be non-negative.")
    except (ValueError, TypeError) as exc:
        errors.append(f"Gate 6: invalid unallocated_budget_usd: {exc}")

    rationale = row.get("rationale")
    if not isinstance(rationale, str) or "\n" in rationale or "\r" in rationale or not rationale.strip():
        errors.append("Gate 6: rationale must be a non-empty single-line string.")

    parsed_cells: dict[str, list[Any]] = {}
    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        raw = row.get(col, "")
        if not isinstance(raw, str):
            errors.append(f"Gate 6: {col} must be a string.")
            continue
        if "\n" in raw or "\r" in raw:
            errors.append(f"Gate 6: {col} contains newline characters.")
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"Gate 6: {col} invalid JSON: {exc}")
            continue
        if not isinstance(loaded, list):
            errors.append(f"Gate 6: {col} must parse to a JSON array.")
            continue
        if any(not isinstance(item, dict) for item in loaded):
            errors.append(f"Gate 6: {col} elements must all be JSON objects.")
            continue
        parsed_cells[col] = loaded

    if "decision_metrics_json" in parsed_cells:
        errors.extend(_validate_decision_metrics_rows(parsed_cells["decision_metrics_json"]))

    for idx, ref in enumerate(parsed_cells.get("evidence_refs_json", [])):
        if not str(ref.get("source_id") or "").strip() or not str(ref.get("detail") or "").strip():
            errors.append(f"Gate 6: evidence_refs[{idx}] requires non-empty source_id and detail.")

    return len(errors) == 0, errors, parsed_cells


def _alloc_map_from_items(items: Sequence[dict[str, Any]]) -> dict[tuple[str, str], Decimal]:
    out: dict[tuple[str, str], Decimal] = {}
    for item in items:
        scope_obj = item.get("scope") if isinstance(item.get("scope"), dict) else {}
        sid = str(scope_obj.get("scope_id") or item.get("scope_id") or "").strip()
        aid = str(item.get("ad_variant_id") or "").strip()
        amt = to_decimal(item.get("allocation_usd"), field_name="allocation_usd")
        if sid and aid and amt is not None:
            key = (sid, aid)
            out[key] = out.get(key, Decimal("0")) + amt
    return out


def _compute_allocation_objective_value(
    allocs: Sequence[Allocation],
    pkg: CaseEvidencePackage,
    perf: PerformanceSummary,
) -> Decimal:
    """Compute exact deterministic optimization objective value for an allocation list."""
    if not allocs:
        return Decimal("0")

    objective = pkg.request.objective
    if pkg.instructions.fixed_booking_options:
        matched = find_matching_fixed_option_subset(list(allocs), pkg)
        if matched is None:
            return Decimal("-1")
        if objective == "net_value":
            fin_by_sa = {
                (ev.scope_id, ev.ad_id): ev
                for ev in perf.financial_evaluation.variant_evaluations
            }
            vmap = {(v.scope_id, v.ad_id): v for v in perf.variant_metrics}
            total = Decimal("0")
            for a in allocs:
                k = (a.scope_id, a.ad_variant_id)
                v = vmap.get(k)
                if v is not None:
                    total += _variant_efficiency_rate(v, fin_by_sa.get(k), objective) * a.allocation_usd
            return total
        if objective == "cost_per_outcome":
            tot_spend = sum((o.total_spend_usd for o in matched), Decimal("0"))
            tot_out = sum(o.total_qualifying_outcomes for o in matched)
            return (Decimal(tot_out) / tot_spend) if tot_spend > Decimal("0") else Decimal("0")
        return Decimal(sum(o.total_qualifying_outcomes for o in matched))

    vmap = {(v.scope_id, v.ad_id): v for v in perf.variant_metrics}
    fin_by_sa = {
        (ev.scope_id, ev.ad_id): ev
        for ev in perf.financial_evaluation.variant_evaluations
    }
    total_obj = Decimal("0")
    for a in allocs:
        k = (a.scope_id, a.ad_variant_id)
        v = vmap.get(k)
        if v is None:
            continue
        fin_ev = fin_by_sa.get(k)
        if (v.is_indivisible_block or pkg.instructions.is_reservation_alternative_mode) and fin_ev is not None:
            if objective == "net_value" and fin_ev.projected_net_value_usd is not None:
                total_obj += fin_ev.projected_net_value_usd
                continue
            if objective == "max_confirmed_outcomes" and fin_ev.projected_outcomes is not None:
                total_obj += Decimal(fin_ev.projected_outcomes)
                continue
        rate = _variant_efficiency_rate(v, fin_ev, objective)
        total_obj += rate * a.allocation_usd
    return total_obj


def _evaluate_layer1_case(
    *,
    case_id: str,
    row: Mapping[str, str],
    fieldnames: Sequence[str] | None,
    pkg: CaseEvidencePackage,
    perf: PerformanceSummary,
    sample_reference_row: Mapping[str, str] | None,
    validator: DecisionValidator,
) -> tuple[CaseLayer1Result, dict[str, list[Any]], int, int]:
    """Run Layer 1 schema, 6-gate constraint, calculation, and reference/oracle checks."""
    schema_ok, schema_errors, parsed_cells = _parse_and_validate_row_schema(row, fieldnames)
    forbidden_ids = _collect_extra_forbidden_ids(pkg)

    alloc_items = parsed_cells.get("allocations_json", [])
    dm_items = parsed_cells.get("decision_metrics_json", [])
    cr_items = parsed_cells.get("creative_recommendations_json", [])
    cmp_items = parsed_cells.get("comparisons_json", [])
    ref_items = parsed_cells.get("evidence_refs_json", [])

    allocs: list[Allocation] = []
    constraint_errors: list[str] = []
    gate_results: dict[str, bool] = {}

    try:
        allocs = [Allocation.model_validate(a) for a in alloc_items]
        unalloc_dec = to_decimal(row.get("unallocated_budget_usd"), field_name="unallocated_budget_usd")
        if unalloc_dec is None:
            raise ValueError("missing unallocated_budget_usd")
        ev_records = [
            EvidenceRecord(
                source_id=str(r.get("source_id") or ""),
                record_type="request",
                detail=str(r.get("detail") or ""),
                as_of_valid=str(r.get("source_id") or "") not in forbidden_ids,
            )
            for r in ref_items
            if str(r.get("source_id") or "").strip() and str(r.get("detail") or "").strip()
        ]
        decision = Decision(
            case_id=case_id,
            allocations=allocs,
            unallocated_budget_usd=unalloc_dec,
            decision_metrics=dm_items,
            creative_recommendations=cr_items,
            comparisons=cmp_items,
            evidence_refs=ev_records,
            rationale=str(row.get("rationale") or ""),
        )
        val_res = validator.validate(decision, pkg, perf, forbidden_source_ids=forbidden_ids)
        gate_results = dict(val_res.gate_results)
        constraint_errors.extend(val_res.errors)
    except Exception as exc:
        constraint_errors.append(f"Decision validation failed: {exc}")

    # Include schema errors that were not already captured by Gate 6
    for serr in schema_errors:
        if serr not in constraint_errors:
            constraint_errors.append(serr)

    # Calculation accuracy checks on decision_metrics_json, budget arithmetic, and proposed test financials
    vmap = {(v.scope_id, v.ad_id): v for v in perf.variant_metrics}
    calc_checks = 0
    calc_errors: list[str] = []

    calc_checks += 1
    try:
        spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
        unalloc_dec = to_decimal(row.get("unallocated_budget_usd"), field_name="unallocated_budget_usd")
        if unalloc_dec is None or round_decimal(spent + unalloc_dec) != round_decimal(pkg.request.budget_usd):
            calc_errors.append(
                f"Budget arithmetic mismatch: spent={spent} + unallocated={unalloc_dec} != {pkg.request.budget_usd}."
            )
    except Exception as exc:
        calc_errors.append(f"Budget arithmetic error: {exc}")

    for dm in dm_items:
        scope_id = str((dm.get("scope") or {}).get("scope_id") or "").strip()
        ad_id = str(dm.get("ad_variant_id") or "").strip()
        v = vmap.get((scope_id, ad_id))
        calc_checks += 1
        if v is None:
            calc_errors.append(f"decision_metrics references unknown variant ({scope_id}, {ad_id}).")
            continue

        primary = dm.get("primary") if isinstance(dm.get("primary"), dict) else {}
        p_val = primary.get("value")
        p_stat = primary.get("status")
        if p_stat != v.primary_status:
            calc_checks += 1
            calc_errors.append(
                f"Primary metric status mismatch for ({scope_id}, {ad_id}): got {p_stat!r}, expected {v.primary_status!r}."
            )
        elif v.primary_status == "confirmed" and v.primary_metric_value is not None:
            calc_checks += 1
            if p_val is None or abs(Decimal(str(p_val)) - v.primary_metric_value) > Decimal("0.05"):
                calc_errors.append(
                    f"Primary metric mismatch for ({scope_id}, {ad_id}): got {p_val}, expected {v.primary_metric_value}."
                )
        elif v.primary_status == "pending" and p_val is not None:
            calc_checks += 1
            calc_errors.append(f"Pending primary metric for ({scope_id}, {ad_id}) must be null, got {p_val}.")

        secondary = dm.get("secondary") if isinstance(dm.get("secondary"), dict) else {}
        s_val = secondary.get("value")
        s_stat = secondary.get("status")
        if s_stat != v.secondary_status:
            calc_checks += 1
            calc_errors.append(
                f"Secondary metric status mismatch for ({scope_id}, {ad_id}): got {s_stat!r}, expected {v.secondary_status!r}."
            )
        elif v.secondary_status == "confirmed" and v.secondary_rate_pct is not None:
            calc_checks += 1
            if s_val is None or abs(Decimal(str(s_val)) - v.secondary_rate_pct) > Decimal("0.05"):
                calc_errors.append(
                    f"Secondary metric mismatch for ({scope_id}, {ad_id}): got {s_val}, expected {v.secondary_rate_pct}."
                )
            if secondary.get("meets_limit") is not v.secondary_meets_limit:
                calc_checks += 1
                calc_errors.append(
                    f"Secondary meets_limit mismatch for ({scope_id}, {ad_id}): got {secondary.get('meets_limit')}, expected {v.secondary_meets_limit}."
                )
        elif v.secondary_status == "pending" and (s_val is not None or secondary.get("meets_limit") is not None):
            calc_checks += 1
            calc_errors.append(f"Pending secondary metric for ({scope_id}, {ad_id}) must have null value/meets_limit.")

    # Proposed test cost & deadline verification evaluated at planned_rollout_spend_usd=spent
    effective_perf = (
        analyze_ad_and_scope_performance(pkg, planned_rollout_spend_usd=spent)
        if spent > Decimal("0") and perf.financial_evaluation.planned_rollout_spend_usd != spent
        else perf
    )
    fin = effective_perf.financial_evaluation
    slot = fin.recommended_test_slot or (fin.test_slot_evaluations[0] if fin.test_slot_evaluations else None)
    for cmp_item in cmp_items:
        if str(cmp_item.get("status") or "").strip().lower() != "proposed":
            continue
        expected_cost = (
            slot.total_test_cost_usd
            if slot is not None and slot.total_test_cost_usd is not None
            else fin.estimated_question_test_cost_usd
        )
        if expected_cost is not None and "estimated_cost_usd" in cmp_item and cmp_item["estimated_cost_usd"] is not None:
            calc_checks += 1
            got_cost = to_decimal(cmp_item["estimated_cost_usd"], field_name="estimated_cost_usd")
            if got_cost is None or abs(got_cost - expected_cost) > Decimal("0.05"):
                calc_errors.append(
                    f"Proposed test estimated_cost_usd={got_cost} != expected {expected_cost}."
                )
        expected_avail = (
            slot.available_for_test_usd
            if slot is not None and slot.available_for_test_usd is not None
            else fin.available_for_test_usd
        )
        if "available_for_test_usd" in cmp_item and cmp_item["available_for_test_usd"] is not None:
            calc_checks += 1
            got_avail = to_decimal(cmp_item["available_for_test_usd"], field_name="available_for_test_usd")
            if got_avail is None or abs(got_avail - expected_avail) > Decimal("0.05"):
                calc_errors.append(
                    f"Proposed test available_for_test_usd={got_avail} != expected {expected_avail}."
                )
        expected_fits_budget = (
            slot.fits_budget
            if slot is not None and slot.fits_budget is not None
            else fin.question_test_fits_budget
        )
        if "fits_budget" in cmp_item and expected_fits_budget is not None:
            calc_checks += 1
            if bool(cmp_item["fits_budget"]) != bool(expected_fits_budget):
                calc_errors.append(
                    f"Proposed test fits_budget={cmp_item['fits_budget']} != expected {expected_fits_budget}."
                )
        if "fits_deadline" in cmp_item and slot is not None and slot.fits_deadline is not None:
            calc_checks += 1
            if bool(cmp_item["fits_deadline"]) != bool(slot.fits_deadline):
                calc_errors.append(
                    f"Proposed test fits_deadline={cmp_item['fits_deadline']} != expected {slot.fits_deadline}."
                )

    calculation_accuracy = (
        round(max(0, calc_checks - len(calc_errors)) / calc_checks, 6) if calc_checks > 0 else 1.0
    )

    # Reference / oracle decision match
    decision_errors: list[str] = []
    actual_map = _alloc_map_from_items(alloc_items)
    actual_unalloc = to_decimal(row.get("unallocated_budget_usd"), field_name="unallocated_budget_usd")

    if sample_reference_row is not None:
        matched_source: Literal["sample_output", "oracle_baseline"] = "sample_output"
        ref_allocs = json.loads(sample_reference_row["allocations_json"])
        ref_map = _alloc_map_from_items(ref_allocs)
        ref_unalloc = to_decimal(sample_reference_row["unallocated_budget_usd"], field_name="unallocated_budget_usd")
        if actual_map != ref_map:
            decision_errors.append(f"Allocation mismatch vs {matched_source}: got {actual_map}, expected {ref_map}.")
        if actual_unalloc is None or ref_unalloc is None or round_decimal(actual_unalloc) != round_decimal(ref_unalloc):
            decision_errors.append(
                f"Unallocated budget mismatch vs {matched_source}: got {actual_unalloc}, expected {ref_unalloc}."
            )
    else:
        matched_source = "oracle_baseline"
        oracle_allocs = optimize_campaign_allocation(pkg, perf)
        ref_map = {(a.scope_id, a.ad_variant_id): a.allocation_usd for a in oracle_allocs}
        ref_unalloc = max(Decimal("0"), pkg.request.budget_usd - sum(ref_map.values(), Decimal("0")))
        if actual_map != ref_map or actual_unalloc is None or round_decimal(actual_unalloc) != round_decimal(ref_unalloc):
            # Allow tied optimal allocations when constraints are 100% satisfied and objective value matches oracle
            oracle_obj = _compute_allocation_objective_value(oracle_allocs, pkg, perf)
            actual_obj = _compute_allocation_objective_value(allocs, pkg, perf)
            tied_optimal = (
                len(constraint_errors) == 0
                and schema_ok
                and abs(actual_obj - oracle_obj) <= Decimal("0.0001")
                and (not ref_map or bool(actual_map))
            )
            if not tied_optimal:
                if actual_map != ref_map:
                    decision_errors.append(
                        f"Allocation mismatch vs {matched_source}: got {actual_map} (obj={actual_obj}), "
                        f"expected {ref_map} (obj={oracle_obj})."
                    )
                if actual_unalloc is None or round_decimal(actual_unalloc) != round_decimal(ref_unalloc):
                    decision_errors.append(
                        f"Unallocated budget mismatch vs {matched_source}: got {actual_unalloc}, expected {ref_unalloc}."
                    )

    constraint_violations = len(constraint_errors)
    if constraint_violations == 0:
        constraint_compliance = 1.0
    elif gate_results:
        passed_gates = sum(1 for v in gate_results.values() if v)
        constraint_compliance = min(0.99, round(passed_gates / len(gate_results), 6))
    else:
        constraint_compliance = 0.0

    decision_correct = (len(decision_errors) == 0) and (constraint_violations == 0) and schema_ok
    challenge_score = round(
        0.50 * (1.0 if decision_correct else 0.0)
        + 0.25 * constraint_compliance
        + 0.15 * calculation_accuracy
        + 0.10 * (1.0 if schema_ok else 0.0),
        6,
    )

    return (
        CaseLayer1Result(
            output_valid=schema_ok,
            schema_errors=schema_errors,
            constraint_violations=constraint_violations,
            constraint_errors=constraint_errors,
            constraint_compliance=constraint_compliance,
            decision_correct=decision_correct,
            decision_errors=decision_errors,
            calculation_accuracy=calculation_accuracy,
            calculation_errors=calc_errors,
            challenge_score=challenge_score,
            matched_reference_source=matched_source,
        ),
        parsed_cells,
        calc_checks,
        len(calc_errors),
    )


def _expected_tools_for_case(
    pkg: CaseEvidencePackage,
    *,
    final_state: str | None = None,
) -> set[str]:
    """Return expected tool names for a case, scoped for early NEEDS_CLARIFICATION/FAILED stops."""
    if final_state == "NEEDS_CLARIFICATION":
        return {
            "validate_request",
            "load_campaign_brief",
            "build_evidence_package",
            "extract_campaign_objective",
        }
    if final_state == "FAILED":
        return {"validate_request"}

    expected = set(_CORE_REQUIRED_TOOLS)
    if pkg.ab_comparisons:
        expected.add("load_ab_tests")
    case_ad_ids = {d.ad_id for d in pkg.deliveries} | set(pkg.instructions.referenced_ad_ids)
    if not case_ad_ids:
        case_ad_ids = {a.ad_id for a in pkg.campaign_ads}
    has_images = any(
        m.media_type == "image" and m.exists and m.path_safe
        for a in pkg.campaign_ads
        if a.ad_id in case_ad_ids
        for m in a.media_assets
    )
    has_videos = any(
        m.media_type == "video" and m.exists and m.path_safe
        for a in pkg.campaign_ads
        if a.ad_id in case_ad_ids
        for m in a.media_assets
    )
    if has_images:
        expected.add("inspect_image_asset")
    if has_videos:
        expected.add("load_video_segment_metrics")
    return expected


def _run_auxiliary_llm_judge(
    *,
    llm_client: Any,
    case_id: str,
    row: Mapping[str, str],
    pkg: CaseEvidencePackage,
) -> tuple[float | None, str | None]:
    """Run optional auxiliary qualitative judge on creative/comparison wording (never sole grader)."""
    prompt_payload = {
        "case_id": case_id,
        "question": pkg.request.raw_question,
        "rationale": row.get("rationale", ""),
        "creative_recommendations_json": row.get("creative_recommendations_json", "[]"),
        "comparisons_json": row.get("comparisons_json", "[]"),
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are an auxiliary qualitative marketing review judge. "
                "Score clarity and helpfulness of the rationale, creative recommendations, and comparison wording "
                'from 0.0 to 1.0. Return ONLY JSON: {"score": float, "notes": string}.'
            ),
        },
        {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False)},
    ]
    try:
        resp = llm_client.chat_complete(messages, expect_json=True, request_id=f"judge:{case_id}")
        parsed = resp.parsed_json if isinstance(getattr(resp, "parsed_json", None), dict) else None
        if parsed is None and getattr(resp, "content", ""):
            extracted = extract_json_from_text(resp.content)
            if isinstance(extracted, dict):
                parsed = extracted
        if isinstance(parsed, dict) and "score" in parsed:
            score = max(0.0, min(1.0, float(parsed["score"])))
            notes = sanitize_text(str(parsed.get("notes") or ""), single_line=True)
            return round(score, 4), notes
    except Exception as exc:  # pragma: no cover - defensive fallback
        return None, sanitize_text(f"LLM judge skipped: {exc}", single_line=True)
    return None, None


def _evaluate_layer2_case(
    *,
    case_id: str,
    row: Mapping[str, str],
    parsed_cells: dict[str, list[Any]],
    pkg: CaseEvidencePackage,
    layer1: CaseLayer1Result,
    calc_checks: int,
    calc_error_count: int,
    trace_path: Path | None,
    llm_judge: bool,
    llm_client: Any | None,
) -> tuple[CaseLayer2Result, list[str], dict[str, Any]]:
    """Run Layer 2 evidence, tool trajectory, hallucination, and optional LLM-judge checks."""
    valid_ids, ineligible_or_peer_scopes, known_scopes, known_ads = _collect_valid_source_ids(pkg)
    forbidden_ids = _collect_extra_forbidden_ids(pkg)

    evidence_errors: list[str] = []
    hallucination_errors: list[str] = []
    total_claims = 0
    hallucinated_claims = 0

    if not pkg.campaign_brief or not pkg.campaign_brief.campaign_id:
        evidence_errors.append("Missing campaign_brief for case.")

    ref_items = parsed_cells.get("evidence_refs_json", [])
    if not ref_items:
        evidence_errors.append("evidence_refs_json is empty.")

    for ref in ref_items:
        sid = str(ref.get("source_id") or "").strip()
        total_claims += 1
        if sid in forbidden_ids:
            evidence_errors.append(f"Forbidden temporal/non-effective source_id cited: '{sid}'.")
        if sid not in valid_ids:
            hallucinated_claims += 1
            hallucination_errors.append(f"Hallucinated unknown evidence source_id: '{sid}'.")
            evidence_errors.append(f"Unknown evidence source_id '{sid}' not in case records.")

    for alloc in parsed_cells.get("allocations_json", []):
        scope_id = str((alloc.get("scope") or {}).get("scope_id") or alloc.get("scope_id") or "").strip()
        ad_id = str(alloc.get("ad_variant_id") or "").strip()
        total_claims += 1
        if scope_id in ineligible_or_peer_scopes:
            evidence_errors.append(f"Allocated to ineligible or peer scope '{scope_id}'.")
        if (scope_id and scope_id not in known_scopes) or (ad_id and ad_id not in known_ads):
            hallucinated_claims += 1
            hallucination_errors.append(f"Hallucinated allocation placement ({scope_id}, {ad_id}).")

    for cr in parsed_cells.get("creative_recommendations_json", []):
        sid = cr.get("source_id")
        if isinstance(sid, str) and sid.strip():
            total_claims += 1
            if sid.strip() in forbidden_ids:
                evidence_errors.append(f"Creative recommendation cites forbidden source_id '{sid}'.")
            if sid.strip() not in valid_ids:
                hallucinated_claims += 1
                hallucination_errors.append(f"Hallucinated creative source_id '{sid}'.")

    for cmp_item in parsed_cells.get("comparisons_json", []):
        cid_ref = cmp_item.get("comparison_id")
        if isinstance(cid_ref, str) and cid_ref.strip():
            total_claims += 1
            if cid_ref.strip() in forbidden_ids:
                evidence_errors.append(f"Comparison cites forbidden comparison_id '{cid_ref}'.")
            if cid_ref.strip() not in valid_ids:
                hallucinated_claims += 1
                hallucination_errors.append(f"Hallucinated comparison_id '{cid_ref}'.")

    total_claims += calc_checks
    hallucinated_claims += calc_error_count
    hallucination_errors.extend(layer1.calculation_errors)
    hallucination_rate = round(hallucinated_claims / max(total_claims, 1), 6)

    # Trace inspection when <case_id>.jsonl exists
    trace_available = trace_path is not None and trace_path.is_file()
    tool_selection_accuracy = 1.0
    tool_argument_accuracy = 1.0
    tool_efficiency = 1.0
    tool_errors: list[str] = []
    step_count = 0
    retry_count = 0
    repaired = False
    relevant_steps: list[str] = []
    trace_meta: dict[str, Any] = {}
    called_names: set[str] = set()

    if trace_available and trace_path is not None:
        events = TraceManager.load_trace(trace_path)
        tool_events = [e for e in events if e.get("event_type") == "tool_call"]
        transitions = [e for e in events if e.get("event_type") == "state_transition"]
        val_events = [e for e in events if e.get("event_type") == "validation"]
        run_summaries = [e for e in events if e.get("event_type") == "run_summary"]
        run_sum = run_summaries[-1] if run_summaries else {}
        trace_meta = dict(run_sum)

        step_count = len(transitions) or len(run_sum.get("completed_states", [])) or len(tool_events)
        retry_count = int(run_sum.get("retry_count", 0))
        repaired = bool(val_events[-1].get("repaired", False)) if val_events else (retry_count > 0)

        called_names = {str(tc.get("tool_name") or "") for tc in tool_events if tc.get("tool_name")}
        final_state_str = str(run_sum.get("final_state") or "").strip() or None
        expected_tools = _expected_tools_for_case(pkg, final_state=final_state_str)
        missing_tools = sorted(expected_tools - called_names)
        if expected_tools:
            tool_selection_accuracy = round(len(expected_tools & called_names) / len(expected_tools), 6)
        if missing_tools:
            tool_errors.append(f"Missing expected tools in trace: {missing_tools}.")

        bad_arg_calls = 0
        dup_counter: dict[tuple[str, str, str], int] = {}
        for tc in tool_events:
            tname = str(tc.get("tool_name") or "")
            args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else tc.get("args")
            call_bad = False
            if isinstance(args, dict):
                if "case_id" in args and str(args["case_id"]) != case_id:
                    call_bad = True
                    tool_errors.append(f"Tool {tname} called with wrong case_id={args['case_id']!r}.")
                if "scope_id" in args and str(args["scope_id"]) not in known_scopes:
                    call_bad = True
                    tool_errors.append(f"Tool {tname} called with unknown scope_id={args['scope_id']!r}.")
                if "ad_id" in args and str(args["ad_id"]) not in known_ads:
                    call_bad = True
                    tool_errors.append(f"Tool {tname} called with unknown ad_id={args['ad_id']!r}.")

            src_ids = [str(s) for s in (tc.get("source_ids") or []) if isinstance(s, str)]
            for sid in src_ids:
                if _CASE_ID_RE.match(sid) and sid != case_id:
                    call_bad = True
                    tool_errors.append(f"Tool {tname} returned foreign case source_id={sid!r}.")

            if tc.get("status") == "error" and tname in _CORE_REQUIRED_TOOLS:
                call_bad = True
                tool_errors.append(f"Required core tool {tname} failed: {tc.get('error')}.")

            if call_bad:
                bad_arg_calls += 1

            args_key = json.dumps(args or {}, sort_keys=True, default=str)
            sig = (tname, str(tc.get("summary") or ""), args_key)
            dup_counter[sig] = dup_counter.get(sig, 0) + 1

        total_tc = len(tool_events)
        if total_tc > 0:
            tool_argument_accuracy = round(max(0, total_tc - bad_arg_calls) / total_tc, 6)
            spam_calls = sum(max(0, cnt - 2) for cnt in dup_counter.values())
            tool_efficiency = round(max(0.0, (total_tc - spam_calls) / total_tc), 6)
            if spam_calls > 0:
                tool_errors.append(f"Detected {spam_calls} redundant duplicate tool call(s).")

        relevant_steps = [
            f"{tr.get('to_state')} ({tr.get('summary')})"
            for tr in transitions
            if tr.get("to_state")
            in {
                "CONTEXT_LOADING",
                "TEMPORAL_VALIDATION",
                "AB_TEST_ANALYSIS",
                "ALLOCATION_OPTIMIZATION",
                "DECISION_VALIDATION",
                "REPAIR",
                "COMPLETED",
                "FAILED",
            }
        ][:6]
    else:
        relevant_steps = [
            f"schema_valid={layer1.output_valid}",
            f"constraints={len(layer1.constraint_errors)} errors",
            f"reference={layer1.matched_reference_source}",
        ]

    evidence_correctness = (len(evidence_errors) == 0) and (
        not trace_available or ("load_campaign_brief" in called_names)
    )
    evidence_verdict: Literal["PASS", "FAIL"] = "PASS" if evidence_correctness else "FAIL"

    reasoning_ok = (
        layer1.calculation_accuracy >= 1.0
        and hallucination_rate == 0.0
        and (
            not trace_available
            or (tool_selection_accuracy >= 1.0 and tool_argument_accuracy >= 1.0)
        )
    )
    reasoning_verdict: Literal["PASS", "FAIL"] = "PASS" if reasoning_ok else "FAIL"

    decision_ok = layer1.output_valid and layer1.constraint_violations == 0 and layer1.decision_correct
    decision_verdict: Literal["PASS", "FAIL"] = "PASS" if decision_ok else "FAIL"
    overall_verdict: Literal["PASS", "FAIL"] = (
        "PASS"
        if evidence_verdict == "PASS" and reasoning_verdict == "PASS" and decision_verdict == "PASS"
        else "FAIL"
    )

    judge_score: float | None = None
    judge_notes: str | None = None
    if llm_judge and llm_client is not None:
        judge_score, judge_notes = _run_auxiliary_llm_judge(
            llm_client=llm_client,
            case_id=case_id,
            row=row,
            pkg=pkg,
        )

    return (
        CaseLayer2Result(
            evidence_correctness=evidence_correctness,
            evidence_errors=evidence_errors,
            trace_available=trace_available,
            tool_selection_accuracy=tool_selection_accuracy,
            tool_argument_accuracy=tool_argument_accuracy,
            tool_efficiency=tool_efficiency,
            tool_errors=tool_errors,
            hallucination_rate=hallucination_rate,
            hallucination_errors=hallucination_errors,
            step_count=step_count,
            retry_count=retry_count,
            repaired=repaired,
            evidence_verdict=evidence_verdict,
            reasoning_verdict=reasoning_verdict,
            decision_verdict=decision_verdict,
            overall_verdict=overall_verdict,
            llm_judge_score=judge_score,
            llm_judge_notes=judge_notes,
        ),
        relevant_steps,
        trace_meta,
    )


def _normalize_usage_summary(
    usage_summary: dict[str, Any] | UsageSummary | TokenUsageLedger | None,
    *,
    cache_dir: Path,
    request_count: int,
) -> dict[str, Any]:
    """Resolve authoritative UsageSummary dict from argument or cache_dir/token_usage_summary.json."""
    if isinstance(usage_summary, TokenUsageLedger):
        return usage_summary.get_summary(request_count=request_count).model_dump(mode="json")
    if isinstance(usage_summary, UsageSummary):
        return usage_summary.model_dump(mode="json")
    if isinstance(usage_summary, dict) and usage_summary:
        return dict(usage_summary)

    cached_path = cache_dir / "token_usage_summary.json"
    if cached_path.is_file():
        try:
            loaded = json.loads(cached_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass

    return {
        "total_calls": 0,
        "successful_calls": 0,
        "failed_calls": 0,
        "total_retries": 0,
        "total_errors": 0,
        "total_validation_errors": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_cached_input_tokens": 0,
        "total_reasoning_tokens": 0,
        "total_tokens": 0,
        "total_latency_ms": 0.0,
        "avg_latency_ms": 0.0,
        "total_estimated_cost_usd": "0.000000",
        "request_count": request_count,
        "by_model": {},
    }


def _extract_per_case_usage_from_results(
    ordered_case_ids: Sequence[str],
    batch_results: Sequence[dict[str, Any] | CaseRunResult] | None,
    trace_meta_by_case: Mapping[str, dict[str, Any]],
    authoritative_usage: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Extract per-case token/call/latency metrics without double-counting shared-ledger snapshots."""
    raw_by_case: dict[str, dict[str, Any]] = {}
    ordered_dicts: list[dict[str, Any]] = []

    if batch_results:
        for item in batch_results:
            d = item.model_dump(mode="json") if isinstance(item, CaseRunResult) else dict(item)
            cid = str(d.get("case_id") or "")
            if cid:
                raw_by_case[cid] = d
                ordered_dicts.append(d)
    else:
        for cid in ordered_case_ids:
            if cid in trace_meta_by_case and trace_meta_by_case[cid]:
                d = dict(trace_meta_by_case[cid])
                raw_by_case[cid] = d
                ordered_dicts.append(d)

    # Detect cumulative shared-ledger snapshots, skipping zero-token cases (e.g. NEEDS_CLARIFICATION)
    auth_tokens = int(authoritative_usage.get("total_tokens", 0) or 0)
    snaps = [
        (
            int((d.get("token_usage") or {}).get("total_tokens", 0) or 0),
            int((d.get("token_usage") or {}).get("total_prompt_tokens", 0) or 0),
            int((d.get("token_usage") or {}).get("total_completion_tokens", 0) or 0),
            int((d.get("token_usage") or {}).get("total_cached_input_tokens", 0) or 0),
            int((d.get("token_usage") or {}).get("total_reasoning_tokens", 0) or 0),
            int(d.get("llm_calls_count", (d.get("token_usage") or {}).get("total_calls", 0)) or 0),
        )
        for d in ordered_dicts
    ]
    active_snaps = [s for s in snaps if s[0] > 0 or s[5] > 0]
    is_cumulative = (
        len(active_snaps) > 1
        and auth_tokens > 0
        and active_snaps[-1][0] == auth_tokens
        and all(active_snaps[i][0] >= active_snaps[i - 1][0] for i in range(1, len(active_snaps)))
        and sum(s[0] for s in active_snaps) > auth_tokens
    )

    per_case: dict[str, dict[str, Any]] = {}
    prev = (0, 0, 0, 0, 0, 0)
    for idx, cid in enumerate(ordered_case_ids):
        d = raw_by_case.get(cid) or trace_meta_by_case.get(cid) or {}
        tu = d.get("token_usage") if isinstance(d.get("token_usage"), dict) else {}
        tot = int(tu.get("total_tokens", 0) or 0)
        inp = int(tu.get("total_prompt_tokens", 0) or 0)
        out = int(tu.get("total_completion_tokens", 0) or 0)
        cached = int(d.get("cached_input_tokens", tu.get("total_cached_input_tokens", 0)) or 0)
        reas = int(d.get("reasoning_tokens", tu.get("total_reasoning_tokens", 0)) or 0)
        llm_calls = int(d.get("llm_calls_count", tu.get("total_calls", 0)) or 0)

        if is_cumulative and cid in raw_by_case:
            cur = (tot, inp, out, cached, reas, llm_calls)
            if cur[0] > 0 or cur[5] > 0:
                tot = max(0, cur[0] - prev[0])
                inp = max(0, cur[1] - prev[1])
                out = max(0, cur[2] - prev[2])
                cached = max(0, cur[3] - prev[3])
                reas = max(0, cur[4] - prev[4])
                llm_calls = max(0, cur[5] - prev[5])
                prev = cur
            else:
                tot = inp = out = cached = reas = llm_calls = 0

        per_case[cid] = {
            "model": str(d.get("model_used") or "deterministic"),
            "prompt_version": str(d.get("prompt_version") or "default"),
            "tool_calls": int(d.get("tool_calls_count", 0) or 0),
            "llm_calls": llm_calls,
            "input_tokens": inp,
            "output_tokens": out,
            "cached_input_tokens": cached,
            "reasoning_tokens": reas,
            "total_tokens": tot if tot > 0 else (inp + out),
            "latency_seconds": round(float(d.get("execution_duration_ms", 0.0) or 0.0) / 1000.0, 4),
            "retry_count": int(d.get("retry_count", 0) or 0),
            "failure_category": d.get("failure_category"),
            "status": str(d.get("status") or d.get("final_state") or "COMPLETED"),
        }
        del idx
    return per_case


def _synthesize_usage_summary_if_empty(
    usage: dict[str, Any],
    per_request: Sequence[PerRequestEvalRecord],
) -> dict[str, Any]:
    """If usage_summary had 0 tokens while per_request records carry actual usage, aggregate cleanly."""
    if int(usage.get("total_tokens", 0) or 0) > 0 or int(usage.get("total_calls", 0) or 0) > 0:
        if not usage.get("request_count"):
            usage["request_count"] = len(per_request)
        return usage

    if not any(r.total_tokens > 0 or r.llm_calls > 0 for r in per_request):
        usage["request_count"] = len(per_request)
        return usage

    ledger = TokenUsageLedger()
    for r in per_request:
        if r.llm_calls > 0 or r.total_tokens > 0:
            ledger.record_call(
                model=r.model or "nvidia/nemotron-3.5-lightning-30b-a3b",
                prompt_tokens=r.input_tokens,
                completion_tokens=r.output_tokens,
                cached_input_tokens=r.cached_input_tokens,
                reasoning_tokens=r.reasoning_tokens,
                latency_ms=r.latency_seconds * 1000.0,
                request_id=r.request_id,
                retries=r.retry_count,
            )
    return ledger.get_summary(request_count=len(per_request)).model_dump(mode="json")


def evaluate_run(
    *,
    output_csv: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    traces_dir: str | Path | None = None,
    dataset_split: Literal["scored", "sample", "all"] | None = None,
    expected_case_ids: Sequence[str] | None = None,
    require_complete_split: bool | None = None,
    usage_summary: dict[str, Any] | UsageSummary | TokenUsageLedger | None = None,
    batch_results: Sequence[dict[str, Any] | CaseRunResult] | None = None,
    llm_judge: bool = False,
    llm_client: Any | None = None,
    write_reports: bool = False,
    evaluation_md_path: str | Path | None = None,
    usage_md_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the 3-layer whole-agent evaluator across output.csv and traces."""
    cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    sync_data_foundation_tool.invoke(
        {"dataset_dir": str(cfg.dataset_dir), "cache_dir": str(cfg.cache_dir), "force_rebuild": False}
    )

    out_path = Path(output_csv).resolve() if output_csv is not None else cfg.output_csv_path
    eff_traces_dir = Path(traces_dir).resolve() if traces_dir is not None else cfg.traces_dir

    if not out_path.is_file():
        return {
            "valid": False,
            "output_csv": str(out_path),
            "dataset_split": dataset_split or "unknown",
            "total_cases": 0,
            "passed_cases": 0,
            "failed_cases": 0,
            "errors": [f"Output CSV not found: {out_path}"],
            "case_verdicts": [],
            "per_request": [],
            "layer1": {},
            "layer2": {},
            "layer3": Layer3AggregateMetrics().model_dump(mode="json"),
            "usage_summary": _normalize_usage_summary(
                usage_summary, cache_dir=cfg.cache_dir, request_count=0
            ),
        }

    fieldnames, csv_rows = _load_csv_rows_by_case(out_path)
    if not csv_rows:
        return {
            "valid": False,
            "output_csv": str(out_path),
            "dataset_split": dataset_split or "unknown",
            "total_cases": 0,
            "passed_cases": 0,
            "failed_cases": 0,
            "errors": ["Output CSV contains 0 data rows."],
            "case_verdicts": [],
            "per_request": [],
            "layer1": {},
            "layer2": {},
            "layer3": Layer3AggregateMetrics().model_dump(mode="json"),
            "usage_summary": _normalize_usage_summary(
                usage_summary, cache_dir=cfg.cache_dir, request_count=0
            ),
        }

    # Load ground-truth sample_output.csv and request splits
    sample_ref_path = cfg.dataset_dir / "sample_output.csv"
    sample_ref_by_id: dict[str, dict[str, str]] = {}
    if sample_ref_path.is_file():
        _, s_rows = _load_csv_rows_by_case(sample_ref_path)
        sample_ref_by_id = {r["case_id"]: r for r in s_rows if r.get("case_id")}

    sample_req_ids: list[str] = []
    if (cfg.dataset_dir / "sample_marketing_requests.csv").is_file():
        _, sr = _load_csv_rows_by_case(cfg.dataset_dir / "sample_marketing_requests.csv")
        sample_req_ids = [r["case_id"] for r in sr if r.get("case_id")]

    scored_req_ids: list[str] = []
    if (cfg.dataset_dir / "marketing_requests.csv").is_file():
        _, mr = _load_csv_rows_by_case(cfg.dataset_dir / "marketing_requests.csv")
        scored_req_ids = [r["case_id"] for r in mr if r.get("case_id")]

    row_by_id: dict[str, dict[str, str]] = {}
    duplicate_case_ids: list[str] = []
    for r in csv_rows:
        cid = str(r.get("case_id") or "").strip()
        if cid in row_by_id:
            duplicate_case_ids.append(cid)
        else:
            row_by_id[cid] = r

    eff_split = dataset_split
    if eff_split is None:
        if all(cid in sample_req_ids for cid in row_by_id):
            eff_split = "sample"
        elif all(cid in scored_req_ids for cid in row_by_id):
            eff_split = "scored"
        else:
            eff_split = "all"

    if expected_case_ids is not None:
        target_case_ids = list(expected_case_ids)
        enforce_completeness = True if require_complete_split is None else bool(require_complete_split)
    elif require_complete_split is True or (dataset_split is not None and require_complete_split is None):
        if eff_split == "sample":
            target_case_ids = sample_req_ids
        elif eff_split == "scored":
            target_case_ids = scored_req_ids
        else:
            target_case_ids = [*scored_req_ids, *sample_req_ids]
        enforce_completeness = True
    else:
        # Preserve CSV order when evaluating subsets or standalone files
        target_case_ids = [str(r.get("case_id") or "").strip() for r in csv_rows]
        if dataset_split == "sample" and len(row_by_id) == len(sample_req_ids):
            target_case_ids = sample_req_ids
        elif dataset_split == "scored" and len(row_by_id) == len(scored_req_ids):
            target_case_ids = scored_req_ids
        enforce_completeness = bool(require_complete_split)

    # Resolve optional auxiliary LLM judge client ONLY when llm_judge=True
    judge_client = None
    if llm_judge:
        if llm_client is not None:
            judge_client = llm_client
        elif cfg.nvidia_api_key.strip():
            judge_client = NVIDIANIMClient(settings=cfg, ledger=TokenUsageLedger())

    validator = DecisionValidator()
    raw_usage = _normalize_usage_summary(
        usage_summary, cache_dir=cfg.cache_dir, request_count=len(target_case_ids)
    )

    # Pre-scan traces so usage deltas can be resolved cleanly
    trace_meta_by_case: dict[str, dict[str, Any]] = {}
    for cid in target_case_ids:
        tpath = TraceManager(eff_traces_dir).trace_path_for(cid)
        if tpath.is_file():
            events = TraceManager.load_trace(tpath)
            rs = [e for e in events if e.get("event_type") == "run_summary"]
            if rs:
                trace_meta_by_case[cid] = rs[-1]

    per_case_usage = _extract_per_case_usage_from_results(
        target_case_ids, batch_results, trace_meta_by_case, raw_usage
    )

    per_request: list[PerRequestEvalRecord] = []
    case_verdicts: list[dict[str, Any]] = []
    top_errors: list[str] = []

    if duplicate_case_ids:
        top_errors.append(f"Duplicate case_ids in output CSV: {duplicate_case_ids}")
    if enforce_completeness:
        unexpected_ids = sorted(set(row_by_id) - set(target_case_ids))
        if unexpected_ids:
            top_errors.append(
                f"Unexpected case_ids not belonging to split '{eff_split}': {unexpected_ids[:10]}"
            )
    if tuple(fieldnames) != OUTPUT_CSV_COLUMNS:
        top_errors.append(f"Invalid CSV header {tuple(fieldnames)} != {OUTPUT_CSV_COLUMNS}")

    for cid in target_case_ids:
        row = row_by_id.get(cid)
        if row is None:
            if enforce_completeness:
                top_errors.append(f"Missing case_id in output CSV: {cid}")
                l1 = CaseLayer1Result(
                    output_valid=False,
                    schema_errors=[f"Missing row for {cid}"],
                    constraint_violations=1,
                    constraint_errors=[f"Missing row for {cid}"],
                    constraint_compliance=0.0,
                    decision_correct=False,
                    decision_errors=[f"Missing row for {cid}"],
                    calculation_accuracy=0.0,
                    challenge_score=0.0,
                )
                l2 = CaseLayer2Result(
                    evidence_correctness=False,
                    evidence_errors=[f"Missing row for {cid}"],
                    evidence_verdict="FAIL",
                    reasoning_verdict="FAIL",
                    decision_verdict="FAIL",
                    overall_verdict="FAIL",
                )
                u_info = per_case_usage.get(cid, {})
                rec = PerRequestEvalRecord(
                    request_id=cid,
                    case_id=cid,
                    model=u_info.get("model", "deterministic"),
                    prompt_version=u_info.get("prompt_version", "default"),
                    success=False,
                    decision_correct=False,
                    output_valid=False,
                    constraint_violations=1,
                    failure_category="missing_output_row",
                    status="MISSING",
                    evidence_verdict="FAIL",
                    reasoning_verdict="FAIL",
                    decision_verdict="FAIL",
                    overall_verdict="FAIL",
                    verdict_reason=f"Missing row for {cid} in output CSV.",
                    relevant_steps=["output_csv_missing_row"],
                    layer1=l1,
                    layer2=l2,
                )
                per_request.append(rec)
                case_verdicts.append(
                    {
                        "case_id": cid,
                        "overall_verdict": "FAIL",
                        "evidence_verdict": "FAIL",
                        "reasoning_verdict": "FAIL",
                        "decision_verdict": "FAIL",
                        "reason": rec.verdict_reason,
                        "relevant_steps": rec.relevant_steps,
                    }
                )
            continue

        pkg = build_case_evidence_package_direct(
            cid, dataset_dir=cfg.dataset_dir, cache_dir=cfg.cache_dir, force_sync=False
        )
        perf = analyze_ad_and_scope_performance(pkg)
        l1, parsed_cells, calc_checks, calc_err_cnt = _evaluate_layer1_case(
            case_id=cid,
            row=row,
            fieldnames=fieldnames,
            pkg=pkg,
            perf=perf,
            sample_reference_row=sample_ref_by_id.get(cid),
            validator=validator,
        )
        tpath = TraceManager(eff_traces_dir).trace_path_for(cid)
        l2, rel_steps, _ = _evaluate_layer2_case(
            case_id=cid,
            row=row,
            parsed_cells=parsed_cells,
            pkg=pkg,
            layer1=l1,
            calc_checks=calc_checks,
            calc_error_count=calc_err_cnt,
            trace_path=tpath,
            llm_judge=llm_judge,
            llm_client=judge_client,
        )

        u_info = per_case_usage.get(cid, {})
        all_reasons = [
            *l2.evidence_errors,
            *l2.tool_errors,
            *l2.hallucination_errors,
            *l1.constraint_errors,
            *l1.decision_errors,
        ]
        if l2.overall_verdict == "PASS":
            reason_txt = (
                f"Matched {l1.matched_reference_source} allocation and passed all 6 constraint gates, "
                f"as_of={pkg.as_of} temporal audit, and calculation checks."
            )
        else:
            reason_txt = sanitize_text("; ".join(dict.fromkeys(all_reasons))[:320], single_line=True)

        success = l2.overall_verdict == "PASS"
        fail_cat = u_info.get("failure_category")
        if not success and not fail_cat:
            if not l1.output_valid:
                fail_cat = "output_schema_error"
            elif l1.constraint_violations > 0:
                fail_cat = "constraint_violation"
            elif not l2.evidence_correctness:
                fail_cat = "evidence_or_temporal_error"
            elif l2.hallucination_rate > 0:
                fail_cat = "hallucination_or_calc_error"
            else:
                fail_cat = "decision_mismatch"

        rec = PerRequestEvalRecord(
            request_id=cid,
            case_id=cid,
            model=str(u_info.get("model") or "deterministic"),
            prompt_version=str(u_info.get("prompt_version") or "default"),
            success=success,
            decision_correct=l1.decision_correct,
            output_valid=l1.output_valid,
            constraint_violations=l1.constraint_violations,
            tool_calls=int(u_info.get("tool_calls", 0)),
            llm_calls=int(u_info.get("llm_calls", 0)),
            input_tokens=int(u_info.get("input_tokens", 0)),
            output_tokens=int(u_info.get("output_tokens", 0)),
            cached_input_tokens=int(u_info.get("cached_input_tokens", 0)),
            reasoning_tokens=int(u_info.get("reasoning_tokens", 0)),
            total_tokens=int(u_info.get("total_tokens", 0)),
            latency_seconds=float(u_info.get("latency_seconds", 0.0)),
            retry_count=int(u_info.get("retry_count", l2.retry_count)),
            failure_category=fail_cat,
            status=str(u_info.get("status") or ("COMPLETED" if success else "FAILED")),
            evidence_verdict=l2.evidence_verdict,
            reasoning_verdict=l2.reasoning_verdict,
            decision_verdict=l2.decision_verdict,
            overall_verdict=l2.overall_verdict,
            verdict_reason=reason_txt,
            relevant_steps=rel_steps,
            layer1=l1,
            layer2=l2,
        )
        per_request.append(rec)
        case_verdicts.append(
            {
                "case_id": cid,
                "overall_verdict": l2.overall_verdict,
                "evidence_verdict": l2.evidence_verdict,
                "reasoning_verdict": l2.reasoning_verdict,
                "decision_verdict": l2.decision_verdict,
                "challenge_score": l1.challenge_score,
                "constraint_violations": l1.constraint_violations,
                "hallucination_rate": l2.hallucination_rate,
                "reason": reason_txt,
                "relevant_steps": rel_steps,
            }
        )

    final_usage = _synthesize_usage_summary_if_empty(raw_usage, per_request)
    n_cases = len(per_request)
    passed_cases = sum(1 for r in per_request if r.overall_verdict == "PASS")
    failed_cases = n_cases - passed_cases

    # Aggregate Layer 1
    avg_challenge_score = round(sum(r.layer1.challenge_score for r in per_request) / max(n_cases, 1), 6)
    exact_decision_accuracy = round(
        sum(1 for r in per_request if r.layer1.decision_correct) / max(n_cases, 1), 6
    )
    avg_calc_accuracy = round(
        sum(r.layer1.calculation_accuracy for r in per_request) / max(n_cases, 1), 6
    )
    avg_constraint_compliance = round(
        sum(r.layer1.constraint_compliance for r in per_request) / max(n_cases, 1), 6
    )
    output_validity = round(
        sum(1 for r in per_request if r.layer1.output_valid) / max(n_cases, 1), 6
    )
    total_constraint_violations = sum(r.constraint_violations for r in per_request)

    # Aggregate Layer 2
    evidence_accuracy = round(
        sum(1 for r in per_request if r.layer2.evidence_correctness) / max(n_cases, 1), 6
    )
    avg_tool_selection = round(
        sum(r.layer2.tool_selection_accuracy for r in per_request) / max(n_cases, 1), 6
    )
    avg_tool_arg = round(
        sum(r.layer2.tool_argument_accuracy for r in per_request) / max(n_cases, 1), 6
    )
    avg_tool_eff = round(
        sum(r.layer2.tool_efficiency for r in per_request) / max(n_cases, 1), 6
    )
    avg_hallucination = round(
        sum(r.layer2.hallucination_rate for r in per_request) / max(n_cases, 1), 6
    )
    avg_step_count = round(sum(r.layer2.step_count for r in per_request) / max(n_cases, 1), 3)
    total_retries = sum(r.retry_count for r in per_request)

    # Aggregate Layer 3 from actual API usage metadata
    total_calls = int(final_usage.get("total_calls", 0) or 0)
    total_input_tokens = int(final_usage.get("total_prompt_tokens", 0) or 0)
    total_output_tokens = int(final_usage.get("total_completion_tokens", 0) or 0)
    total_cached_tokens = int(final_usage.get("total_cached_input_tokens", 0) or 0)
    total_reasoning_tokens = int(final_usage.get("total_reasoning_tokens", 0) or 0)
    total_tokens = int(final_usage.get("total_tokens", total_input_tokens + total_output_tokens) or 0)
    total_cost_usd = float(Decimal(str(final_usage.get("total_estimated_cost_usd", "0") or "0")))
    successful_requests = passed_cases
    successful_decisions = sum(1 for r in per_request if r.decision_correct)
    avg_cost_per_req = round(total_cost_usd / n_cases, 8) if n_cases > 0 else 0.0
    avg_latency_sec = round(
        sum(r.latency_seconds for r in per_request) / max(n_cases, 1), 4
    )
    avg_tokens_per_success = (
        round(total_tokens / successful_requests, 4) if successful_requests > 0 else 0.0
    )
    success_per_1k = (
        round((successful_requests / total_tokens) * 1000.0, 6) if total_tokens > 0 else 0.0
    )
    cost_per_success_dec = (
        round(total_cost_usd / successful_decisions, 8) if successful_decisions > 0 else 0.0
    )
    cost_norm_perf = (
        round(avg_challenge_score / avg_cost_per_req, 6) if avg_cost_per_req > 0.0 else 0.0
    )
    avg_tokens_per_req = (total_tokens / n_cases) if n_cases > 0 else 0.0
    token_cost_ratio = round(avg_tokens_per_req / 1000.0, 6) if total_tokens > 0 else 0.0
    efficiency_score = (
        round((exact_decision_accuracy * avg_constraint_compliance) / token_cost_ratio, 6)
        if token_cost_ratio > 0.0
        else 0.0
    )

    layer3 = Layer3AggregateMetrics(
        total_requests=n_cases,
        successful_requests=successful_requests,
        successful_decisions=successful_decisions,
        total_calls=total_calls,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cached_input_tokens=total_cached_tokens,
        total_reasoning_tokens=total_reasoning_tokens,
        total_tokens=total_tokens,
        total_api_cost_usd=round(total_cost_usd, 6),
        avg_cost_per_request_usd=avg_cost_per_req,
        avg_latency_seconds=avg_latency_sec,
        avg_tokens_per_successful_request=avg_tokens_per_success,
        success_per_1k_tokens=success_per_1k,
        cost_per_successful_decision=cost_per_success_dec,
        cost_normalized_challenge_performance=cost_norm_perf,
        token_cost_ratio=token_cost_ratio,
        efficiency_score=efficiency_score,
    )

    is_valid = (failed_cases == 0) and (len(top_errors) == 0) and (n_cases > 0)
    report: dict[str, Any] = {
        "valid": is_valid,
        "output_csv": str(out_path),
        "dataset_split": eff_split,
        "total_cases": n_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "errors": top_errors,
        "layer1": {
            "challenge_score": avg_challenge_score,
            "exact_decision_accuracy": exact_decision_accuracy,
            "calculation_accuracy": avg_calc_accuracy,
            "constraint_compliance": avg_constraint_compliance,
            "output_validity": output_validity,
            "total_constraint_violations": total_constraint_violations,
        },
        "layer2": {
            "evidence_correctness": evidence_accuracy,
            "tool_selection_accuracy": avg_tool_selection,
            "tool_argument_accuracy": avg_tool_arg,
            "tool_efficiency": avg_tool_eff,
            "hallucination_rate": avg_hallucination,
            "avg_step_count": avg_step_count,
            "total_retries": total_retries,
            "llm_judge_enabled": llm_judge,
        },
        "layer3": layer3.model_dump(mode="json"),
        "usage_summary": final_usage,
        "per_request": [r.model_dump(mode="json") for r in per_request],
        "case_verdicts": case_verdicts,
    }

    if write_reports:
        eval_dest = Path(evaluation_md_path) if evaluation_md_path else (Path(__file__).resolve().parent / "evaluation.md")
        usage_dest = Path(usage_md_path) if usage_md_path else (Path(__file__).resolve().parent / "usage_report.md")
        write_evaluation_report(report, eval_dest)
        write_usage_report(report, usage_dest)
        report["evaluation_md_path"] = str(eval_dest)
        report["usage_report_md_path"] = str(usage_dest)

    return report


def write_evaluation_report(report: Mapping[str, Any], path: Path | str) -> Path:
    """Write 3-layer evaluation summary and one verdict per scored case_id to evaluation.md."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    l1 = report.get("layer1", {})
    l2 = report.get("layer2", {})
    l3 = report.get("layer3", {})
    verdicts = report.get("case_verdicts", [])

    lines: list[str] = [
        "# Whole-Agent 3-Layer Evaluation Report",
        "",
        f"- **Overall Status**: `{'PASS' if report.get('valid') else 'FAIL'}`",
        f"- **Dataset Split**: `{report.get('dataset_split', 'unknown')}`",
        f"- **Output CSV**: `{Path(str(report.get('output_csv', 'output.csv'))).name}`",
        f"- **Cases Passed**: **{report.get('passed_cases', 0)} / {report.get('total_cases', 0)}**",
        "",
        "## Layer 1 — Challenge Benchmark",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Challenge Score | {l1.get('challenge_score', 0.0):.4f} |",
        f"| Exact Decision Accuracy | {l1.get('exact_decision_accuracy', 0.0):.4f} |",
        f"| Calculation Accuracy | {l1.get('calculation_accuracy', 0.0):.4f} |",
        f"| Constraint Compliance | {l1.get('constraint_compliance', 0.0):.4f} |",
        f"| Output Schema Validity | {l1.get('output_validity', 0.0):.4f} |",
        f"| Total Constraint Violations | {l1.get('total_constraint_violations', 0)} |",
        "",
        "## Layer 2 — Agent Trajectory & Grounding",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Evidence Correctness | {l2.get('evidence_correctness', 0.0):.4f} |",
        f"| Tool Selection Accuracy | {l2.get('tool_selection_accuracy', 0.0):.4f} |",
        f"| Tool Argument Accuracy | {l2.get('tool_argument_accuracy', 0.0):.4f} |",
        f"| Tool Efficiency | {l2.get('tool_efficiency', 0.0):.4f} |",
        f"| Hallucination Rate | {l2.get('hallucination_rate', 0.0):.4f} |",
        f"| Avg Steps / Case | {l2.get('avg_step_count', 0.0):.2f} |",
        f"| Total Retries (REPAIR) | {l2.get('total_retries', 0)} |",
        f"| Auxiliary LLM Judge Enabled | `{l2.get('llm_judge_enabled', False)}` |",
        "",
        "## Layer 3 — Efficiency & Cost",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Tokens | {l3.get('total_tokens', 0):,} |",
        f"| Total API Cost (USD) | ${l3.get('total_api_cost_usd', 0.0):.6f} |",
        f"| Avg Latency / Request (s) | {l3.get('avg_latency_seconds', 0.0):.4f} |",
        f"| Avg Tokens / Successful Request | {l3.get('avg_tokens_per_successful_request', 0.0):.2f} |",
        f"| Successes per 1k Tokens | {l3.get('success_per_1k_tokens', 0.0):.4f} |",
        f"| Cost per Successful Decision (USD) | ${l3.get('cost_per_successful_decision', 0.0):.6f} |",
        f"| Cost-Normalized Challenge Performance | {l3.get('cost_normalized_challenge_performance', 0.0):.2f} |",
        f"| Proposed Internal Efficiency Score | {l3.get('efficiency_score', 0.0):.4f} |",
        "",
        f"> Note: {l3.get('efficiency_formula_note', '')}",
        "",
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Verdict | Evidence | Reasoning | Decision | Reason | Relevant Steps |",
        "| --- | :---: | :---: | :---: | :---: | --- | --- |",
    ]

    for v in verdicts:
        cid = v.get("case_id", "")
        reason = str(v.get("reason") or "").replace("|", "\\|")
        steps = "; ".join(str(s) for s in (v.get("relevant_steps") or [])).replace("|", "\\|")
        lines.append(
            f"| `{cid}` | **{v.get('overall_verdict', 'FAIL')}** | "
            f"{v.get('evidence_verdict', 'FAIL')} | {v.get('reasoning_verdict', 'FAIL')} | "
            f"{v.get('decision_verdict', 'FAIL')} | {reason} | {steps} |"
        )

    rendered = redact_secrets("\n".join(lines) + "\n")
    dest.write_text(rendered, encoding="utf-8", newline="\n")
    return dest


def write_usage_report(
    report_or_usage: Mapping[str, Any] | UsageSummary | TokenUsageLedger,
    path: Path | str,
) -> Path:
    """Write token usage and USD cost analysis report matching problem_statement.md."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(report_or_usage, TokenUsageLedger):
        usage = report_or_usage.get_summary().model_dump(mode="json")
    elif isinstance(report_or_usage, UsageSummary):
        usage = report_or_usage.model_dump(mode="json")
    elif "usage_summary" in report_or_usage and isinstance(report_or_usage["usage_summary"], dict):
        usage = dict(report_or_usage["usage_summary"])
    else:
        usage = dict(report_or_usage)

    req_count = int(usage.get("request_count") or 0)
    if req_count == 0 and isinstance(report_or_usage, Mapping) and "total_cases" in report_or_usage:
        req_count = int(report_or_usage.get("total_cases") or 0)

    by_model = usage.get("by_model") if isinstance(usage.get("by_model"), dict) else {}
    total_calls = int(usage.get("total_calls", 0) or 0)
    total_in = int(usage.get("total_prompt_tokens", usage.get("total_input_tokens", 0)) or 0)
    total_out = int(usage.get("total_completion_tokens", usage.get("total_output_tokens", 0)) or 0)
    total_cached = int(usage.get("total_cached_input_tokens", 0) or 0)
    total_reasoning = int(usage.get("total_reasoning_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", total_in + total_out) or 0)
    total_cost = Decimal(str(usage.get("total_estimated_cost_usd", "0") or "0"))

    divisor = Decimal(req_count) if req_count > 0 else Decimal("1")
    avg_tokens_per_req = (total_tokens / req_count) if req_count > 0 else 0.0
    avg_in_per_req = (total_in / req_count) if req_count > 0 else 0.0
    avg_out_per_req = (total_out / req_count) if req_count > 0 else 0.0
    avg_cost_per_req = (total_cost / divisor) if req_count > 0 else Decimal("0.000000")

    providers = sorted({_infer_provider(m) for m in by_model}) if by_model else ["Local Python (Deterministic)"]
    model_names = sorted(by_model.keys()) if by_model else ["deterministic (0 LLM calls)"]

    lines: list[str] = [
        "# Token Usage and Cost Analysis",
        "",
        "## Run Summary",
        "",
        f"- **Providers**: {', '.join(providers)}",
        f"- **Models Used**: {', '.join(f'`{m}`' for m in model_names)}",
        f"- **Requests in Run**: {req_count}",
        f"- **Total Model Calls**: {total_calls:,}",
        f"- **Input (Prompt) Tokens**: {total_in:,}",
        f"- **Output (Completion) Tokens**: {total_out:,}",
        f"- **Cached Input Tokens**: {total_cached:,}",
        f"- **Reasoning Tokens**: {total_reasoning:,}",
        f"- **Total Tokens**: {total_tokens:,}",
        f"- **Average Tokens per Request**: {avg_tokens_per_req:,.2f} (input={avg_in_per_req:,.2f}, output={avg_out_per_req:,.2f})",
        f"- **Estimated Total Cost (USD)**: ${total_cost:.6f}",
        f"- **Estimated Cost per Request (USD)**: ${avg_cost_per_req:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Input | Reasoning | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    if by_model:
        for model_id in sorted(by_model.keys()):
            st = by_model[model_id]
            m_in = int(st.get("prompt_tokens", st.get("input_tokens", 0)) or 0)
            m_out = int(st.get("completion_tokens", st.get("output_tokens", 0)) or 0)
            m_cached = int(st.get("cached_input_tokens", 0) or 0)
            m_reas = int(st.get("reasoning_tokens", 0) or 0)
            m_tot = int(st.get("total_tokens", m_in + m_out) or 0)
            m_calls = int(st.get("calls", 0) or 0)
            m_cost = Decimal(str(st.get("estimated_cost_usd", "0") or "0"))
            lines.append(
                f"| {_infer_provider(model_id)} | `{model_id}` | {m_calls:,} | {m_in:,} | "
                f"{m_out:,} | {m_cached:,} | {m_reas:,} | {m_tot:,} | ${m_cost:.6f} |"
            )
    else:
        lines.append(
            "| Local Python (Deterministic) | `deterministic` | 0 | 0 | 0 | 0 | 0 | 0 | $0.000000 |"
        )

    lines.append(
        f"| **TOTAL** | **All Models** | **{total_calls:,}** | **{total_in:,}** | "
        f"**{total_out:,}** | **{total_cached:,}** | **{total_reasoning:,}** | **{total_tokens:,}** | **${total_cost:.6f}** |"
    )

    lines.extend(
        [
            "",
            "## Pricing Reference (USD per 1M Tokens)",
            "",
            "| Model | Input / 1M | Output / 1M |",
            "| --- | ---: | ---: |",
        ]
    )
    active_models = sorted(by_model.keys()) if by_model else sorted(DEFAULT_MODEL_PRICING.keys())[:4]
    for m in active_models:
        rate = DEFAULT_MODEL_PRICING.get(m, DEFAULT_FALLBACK_PRICING)
        lines.append(f"| `{m}` | ${rate.input_per_1m_usd:.2f} | ${rate.output_per_1m_usd:.2f} |")

    rendered = redact_secrets("\n".join(lines) + "\n")
    dest.write_text(rendered, encoding="utf-8", newline="\n")
    return dest


def run_evaluation(
    *,
    output_csv: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    traces_dir: str | Path | None = None,
    dataset_split: Literal["scored", "sample", "all"] | None = None,
    expected_case_ids: Sequence[str] | None = None,
    require_complete_split: bool | None = None,
    llm_judge: bool = False,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Alias invoked by code/main.py --evaluate."""
    return evaluate_run(
        output_csv=output_csv,
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        traces_dir=traces_dir,
        dataset_split=dataset_split,
        expected_case_ids=expected_case_ids,
        require_complete_split=require_complete_split,
        llm_judge=llm_judge,
        write_reports=write_reports,
    )


evaluate = run_evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 3-Layer Whole-Agent Evaluator or Benchmark.")
    parser.add_argument("--output", type=str, default=None, help="Path to output.csv to evaluate.")
    parser.add_argument(
        "--dataset-split",
        type=str,
        choices=["scored", "sample", "all"],
        default=None,
        help="Expected dataset split.",
    )
    parser.add_argument("--traces-dir", type=str, default=None, help="Traces directory override.")
    parser.add_argument("--llm-judge", action="store_true", help="Enable optional auxiliary LLM judge.")
    parser.add_argument("--evaluation-md", type=str, default=None, help="Output path for evaluation.md.")
    parser.add_argument("--usage-md", type=str, default=None, help="Output path for usage_report.md.")
    parser.add_argument(
        "--benchmark-sample",
        action="store_true",
        help="Run sequential model/prompt benchmark suite on sample split.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional case limit for benchmark.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow partial subset when --dataset-split is specified without failing completeness.",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing benchmark checkpoints.")
    args = parser.parse_args(argv)

    if args.benchmark_sample:
        from evaluation.benchmark import run_sequential_benchmark

        bench = run_sequential_benchmark(limit=args.limit, resume=not args.no_resume)
        print(json.dumps(bench, indent=2, default=str))
        return 0

    req_complete = (
        (args.limit is None and not args.allow_partial)
        if args.dataset_split is not None
        else None
    )
    report = evaluate_run(
        output_csv=args.output,
        traces_dir=args.traces_dir,
        dataset_split=args.dataset_split,
        require_complete_split=req_complete,
        llm_judge=args.llm_judge,
        write_reports=True,
        evaluation_md_path=args.evaluation_md,
        usage_md_path=args.usage_md,
    )
    compact = {k: v for k, v in report.items() if k not in {"per_request", "case_verdicts"}}
    print(json.dumps(compact, indent=2, default=str))
    return 0 if report.get("valid") else 1


if __name__ == "__main__":
    raise SystemExit(main())
