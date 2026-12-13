"""Category 9: OR-Tools Optimization, 6-Gate Validation, Repair, and Formatting tools (10 tools)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, model_validator

from src.analytics import analyze_ad_and_scope_performance
from src.data.canonical_models import Allocation, Decision, EvidenceRecord
from src.decision import (
    OUTPUT_CSV_COLUMNS,
    format_challenge_row,
    is_variant_fundable,
    optimize_campaign_allocation,
    repair_allocation as core_repair_allocation,
    repair_invalid_decision,
    validate_decision_constraints,
)
from src.decision.validator import _validate_output_schema
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    registered_tool,
)


class GenerateCandidateAllocationOutput(ToolOutputBase):
    case_id: str
    candidate_allocations: list[dict[str, Any]] = Field(default_factory=list)
    fundable_variants: list[dict[str, Any]] = Field(default_factory=list)
    excluded_variants: list[dict[str, Any]] = Field(default_factory=list)
    unallocated_budget_usd: str


class OptimizeAllocationOutput(ToolOutputBase):
    case_id: str
    objective: str
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    total_allocated_usd: str
    unallocated_budget_usd: str


class EnforceAllocationConstraintInput(CaseToolInput):
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    repair: bool = True


class EnforceAllocationConstraintOutput(ToolOutputBase):
    case_id: str
    compliant: bool
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class ValidateDecisionOrAllocationsInput(CaseToolInput):
    decision: dict[str, Any] | None = None
    allocations: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def _require_payload(self) -> ValidateDecisionOrAllocationsInput:
        if self.decision is None and self.allocations is None:
            raise ValueError("Provide either 'decision' or 'allocations'.")
        return self


class ValidationResultOutput(ToolOutputBase):
    case_id: str
    validation: dict[str, Any]


class ValidateFinancialConstraintsOutput(ToolOutputBase):
    case_id: str
    valid: bool
    gate_5_passed: bool
    errors: list[str] = Field(default_factory=list)


class RepairAllocationInput(CaseToolInput):
    allocations: list[dict[str, Any]] | None = None
    decision: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _require_alloc_or_decision(self) -> RepairAllocationInput:
        if self.allocations is None and self.decision is None:
            raise ValueError("Provide either 'allocations' or 'decision'.")
        return self


class RepairAllocationOutput(ToolOutputBase):
    case_id: str
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    unallocated_budget_usd: str
    decision: dict[str, Any] | None = None
    validation: dict[str, Any]


class FormatFinalResponseInput(CaseToolInput):
    decision: dict[str, Any] | None = None
    allocations: list[dict[str, Any]] | None = None
    decision_metrics: list[dict[str, Any]] | None = None
    creative_recommendations: list[dict[str, Any]] | None = None
    comparisons: list[dict[str, Any]] | None = None
    evidence_refs: list[dict[str, Any]] | None = None
    rationale: str = ""


class FormatFinalResponseOutput(ToolOutputBase):
    case_id: str
    row: dict[str, str]
    decision: dict[str, Any]


class ValidateOutputSchemaInput(BaseModel):
    decision: dict[str, Any] | None = None
    row: dict[str, str] | None = None
    case_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_decision_or_row(self) -> ValidateOutputSchemaInput:
        if self.decision is None and self.row is None:
            raise ValueError("Either 'decision' or 'row' must be provided.")
        return self


class ValidateOutputSchemaOutput(ToolOutputBase):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)


def _decision_from_inputs(
    *,
    pkg: Any,
    decision_dict: dict[str, Any] | None,
    allocations_list: list[dict[str, Any]] | None,
) -> Decision:
    if decision_dict is not None:
        return Decision.model_validate(decision_dict)
    allocs = [Allocation.model_validate(a) for a in (allocations_list or [])]
    spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
    unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
    return Decision(
        case_id=pkg.case_id,
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        evidence_refs=[
            EvidenceRecord(
                source_id=pkg.case_id,
                record_type="request",
                detail=f"Validated allocation for {pkg.case_id}",
            )
        ],
        rationale=f"Deterministic allocation check for {pkg.case_id}.",
    )


@registered_tool(
    name="generate_candidate_allocation",
    category="decision",
    description="Screen fundable vs excluded variants and generate an initial OR-Tools candidate allocation.",
    input_schema=CaseToolInput,
    output_schema=GenerateCandidateAllocationOutput,
)
def generate_candidate_allocation(
    params: CaseToolInput,
) -> GenerateCandidateAllocationOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    fin_map = {
        (ev.scope_id, ev.ad_id): ev for ev in perf.financial_evaluation.variant_evaluations
    }
    fundable: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for v in perf.variant_metrics:
        ok, reason = is_variant_fundable(v, fin_map.get((v.scope_id, v.ad_id)), pkg)
        item = {"scope_id": v.scope_id, "ad_id": v.ad_id, "reason": reason}
        if ok:
            fundable.append({**item, "effective_max_spend_usd": str(v.effective_max_spend_usd)})
        else:
            excluded.append(item)

    allocs = optimize_campaign_allocation(pkg, perf)
    spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
    unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
    return GenerateCandidateAllocationOutput(
        case_id=pkg.case_id,
        candidate_allocations=[a.to_output_dict() for a in allocs],
        fundable_variants=fundable,
        excluded_variants=excluded,
        unallocated_budget_usd=str(unalloc),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [a.scope_id for a in allocs],
            [a.ad_variant_id for a in allocs],
        ),
    )


@registered_tool(
    name="optimize_allocation",
    category="decision",
    description="Solve exact constrained campaign budget allocation using OR-Tools CP-SAT.",
    input_schema=CaseToolInput,
    output_schema=OptimizeAllocationOutput,
)
def optimize_allocation(params: CaseToolInput) -> OptimizeAllocationOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    allocs = optimize_campaign_allocation(pkg, perf)
    spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
    unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
    return OptimizeAllocationOutput(
        case_id=pkg.case_id,
        objective=pkg.request.objective,
        allocations=[a.to_output_dict() for a in allocs],
        total_allocated_usd=str(spent),
        unallocated_budget_usd=str(unalloc),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [a.scope_id for a in allocs],
            [a.ad_variant_id for a in allocs],
        ),
    )


@registered_tool(
    name="enforce_scope_capacity",
    category="decision",
    description="Validate and optionally clamp allocations against scope eligibility, budget, and scope caps.",
    input_schema=EnforceAllocationConstraintInput,
    output_schema=EnforceAllocationConstraintOutput,
)
def enforce_scope_capacity(
    params: EnforceAllocationConstraintInput,
) -> EnforceAllocationConstraintOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    probe = _decision_from_inputs(pkg=pkg, decision_dict=None, allocations_list=params.allocations)
    val = validate_decision_constraints(probe, pkg, perf)
    scope_errs = [
        e for e in val.errors if e.startswith("Gate 1:") or e.startswith("Gate 2:")
    ]
    out_allocs = probe.allocations
    if scope_errs and params.repair:
        out_allocs = core_repair_allocation(probe.allocations, pkg, perf)
    return EnforceAllocationConstraintOutput(
        case_id=pkg.case_id,
        compliant=len(scope_errs) == 0,
        allocations=[a.to_output_dict() for a in out_allocs],
        violations=scope_errs,
        source_ids=dedupe_source_ids(pkg.case_id, [a.scope_id for a in out_allocs]),
    )


@registered_tool(
    name="enforce_ad_limits",
    category="decision",
    description="Validate and optionally clamp allocations against active ad_limits, indivisible blocks, and shared caps.",
    input_schema=EnforceAllocationConstraintInput,
    output_schema=EnforceAllocationConstraintOutput,
)
def enforce_ad_limits(
    params: EnforceAllocationConstraintInput,
) -> EnforceAllocationConstraintOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    probe = _decision_from_inputs(pkg=pkg, decision_dict=None, allocations_list=params.allocations)
    val = validate_decision_constraints(probe, pkg, perf)
    limit_errs = [e for e in val.errors if e.startswith("Gate 3:")]
    out_allocs = probe.allocations
    if limit_errs and params.repair:
        out_allocs = core_repair_allocation(probe.allocations, pkg, perf)
    return EnforceAllocationConstraintOutput(
        case_id=pkg.case_id,
        compliant=len(limit_errs) == 0,
        allocations=[a.to_output_dict() for a in out_allocs],
        violations=limit_errs,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [a.ad_variant_id for a in out_allocs],
            [d.active_ad_limit.limit_id for d in pkg.deliveries if d.active_ad_limit],
        ),
    )


@registered_tool(
    name="validate_campaign_constraints",
    category="decision",
    description="Validate Gates 1-4 (eligibility, budget/scope caps, ad limits, and temporal cutoff safety).",
    input_schema=ValidateDecisionOrAllocationsInput,
    output_schema=ValidationResultOutput,
)
def validate_campaign_constraints(
    params: ValidateDecisionOrAllocationsInput,
) -> ValidationResultOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    decision = _decision_from_inputs(
        pkg=pkg, decision_dict=params.decision, allocations_list=params.allocations
    )
    val = validate_decision_constraints(decision, pkg, perf)
    return ValidationResultOutput(
        case_id=pkg.case_id,
        validation=val.model_dump(mode="json"),
        source_ids=dedupe_source_ids(pkg.case_id, val.checked_source_ids),
        warnings=list(val.warnings),
    )


@registered_tool(
    name="validate_financial_constraints",
    category="decision",
    description="Validate Gate 5 (confirmed primary/secondary limits, min outcomes, positive net_value, fixed bundles).",
    input_schema=ValidateDecisionOrAllocationsInput,
    output_schema=ValidateFinancialConstraintsOutput,
)
def validate_financial_constraints(
    params: ValidateDecisionOrAllocationsInput,
) -> ValidateFinancialConstraintsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    decision = _decision_from_inputs(
        pkg=pkg, decision_dict=params.decision, allocations_list=params.allocations
    )
    val = validate_decision_constraints(decision, pkg, perf)
    g5_errs = [e for e in val.errors if e.startswith("Gate 5:")]
    return ValidateFinancialConstraintsOutput(
        case_id=pkg.case_id,
        valid=len(g5_errs) == 0,
        gate_5_passed=bool(val.gate_results.get("gate_5_financial_and_secondary", False)),
        errors=g5_errs,
        source_ids=dedupe_source_ids(pkg.case_id, [a.scope_id for a in decision.allocations]),
        warnings=list(val.warnings),
    )


@registered_tool(
    name="validate_allocation",
    category="decision",
    description="Run all 6 deterministic DecisionValidator gates on a candidate Decision or allocation list.",
    input_schema=ValidateDecisionOrAllocationsInput,
    output_schema=ValidationResultOutput,
)
def validate_allocation(params: ValidateDecisionOrAllocationsInput) -> ValidationResultOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    decision = _decision_from_inputs(
        pkg=pkg, decision_dict=params.decision, allocations_list=params.allocations
    )
    val = validate_decision_constraints(decision, pkg, perf)
    return ValidationResultOutput(
        case_id=pkg.case_id,
        validation=val.model_dump(mode="json"),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            val.checked_source_ids,
            [a.scope_id for a in decision.allocations],
            [a.ad_variant_id for a in decision.allocations],
        ),
        warnings=list(val.warnings),
    )


@registered_tool(
    name="repair_allocation",
    category="decision",
    description="Deterministically clamp, drop, or fallback-reoptimize invalid allocations or Decisions.",
    input_schema=RepairAllocationInput,
    output_schema=RepairAllocationOutput,
)
def repair_allocation(params: RepairAllocationInput) -> RepairAllocationOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    if params.decision is not None:
        raw_dec = Decision.model_validate(params.decision)
        repaired_dec = repair_invalid_decision(raw_dec, pkg, perf)
        val = repaired_dec.validation or validate_decision_constraints(repaired_dec, pkg, perf)
        return RepairAllocationOutput(
            case_id=pkg.case_id,
            allocations=[a.to_output_dict() for a in repaired_dec.allocations],
            unallocated_budget_usd=str(repaired_dec.unallocated_budget_usd),
            decision=repaired_dec.model_dump(mode="json"),
            validation=val.model_dump(mode="json"),
            source_ids=dedupe_source_ids(
                pkg.case_id, [a.scope_id for a in repaired_dec.allocations]
            ),
        )

    raw_allocs = [Allocation.model_validate(a) for a in (params.allocations or [])]
    repaired = core_repair_allocation(raw_allocs, pkg, perf)
    spent = sum((a.allocation_usd for a in repaired), Decimal("0"))
    unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
    probe = _decision_from_inputs(pkg=pkg, decision_dict=None, allocations_list=dump_models(repaired))
    val = validate_decision_constraints(probe, pkg, perf)
    return RepairAllocationOutput(
        case_id=pkg.case_id,
        allocations=[a.to_output_dict() for a in repaired],
        unallocated_budget_usd=str(unalloc),
        decision=None,
        validation=val.model_dump(mode="json"),
        source_ids=dedupe_source_ids(pkg.case_id, [a.scope_id for a in repaired]),
    )


@registered_tool(
    name="format_final_response",
    category="decision",
    description="Format a Decision into the strict 8-column output.csv contract row with compact single-line JSON.",
    input_schema=FormatFinalResponseInput,
    output_schema=FormatFinalResponseOutput,
)
def format_final_response(params: FormatFinalResponseInput) -> FormatFinalResponseOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    if params.decision is not None:
        decision = Decision.model_validate(params.decision)
    else:
        allocs = [Allocation.model_validate(a) for a in (params.allocations or [])]
        spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
        unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
        refs = (
            [EvidenceRecord.model_validate(r) for r in params.evidence_refs]
            if params.evidence_refs
            else [
                EvidenceRecord(
                    source_id=pkg.case_id,
                    record_type="request",
                    detail=pkg.evidence_refs_index.get(pkg.case_id, f"Request {pkg.case_id}"),
                )
            ]
        )
        decision = Decision(
            case_id=pkg.case_id,
            allocations=allocs,
            unallocated_budget_usd=unalloc,
            decision_metrics=params.decision_metrics or [],
            creative_recommendations=params.creative_recommendations or [],
            comparisons=params.comparisons or [],
            evidence_refs=refs,
            rationale=params.rationale or f"Allocation decision for {pkg.case_id}.",
        )
    row = format_challenge_row(decision)
    return FormatFinalResponseOutput(
        case_id=decision.case_id,
        row=row,
        decision=decision.model_dump(mode="json"),
        source_ids=dedupe_source_ids(
            decision.case_id, [r.source_id for r in decision.evidence_refs]
        ),
    )


@registered_tool(
    name="validate_output_schema",
    category="decision",
    description="Verify output.csv 8-column header, single-line JSON cells, and metric status/null rules.",
    input_schema=ValidateOutputSchemaInput,
    output_schema=ValidateOutputSchemaOutput,
)
def validate_output_schema(params: ValidateOutputSchemaInput) -> ValidateOutputSchemaOutput:
    errors: list[str] = []
    cid = params.case_id
    if params.decision is not None:
        decision = Decision.model_validate(params.decision)
        cid = decision.case_id
        errors.extend(_validate_output_schema(decision))
    elif params.row is not None:
        cid = params.row.get("case_id") or cid
        if tuple(params.row.keys()) != OUTPUT_CSV_COLUMNS:
            errors.append(
                f"Row columns {tuple(params.row.keys())} do not match {OUTPUT_CSV_COLUMNS}."
            )

        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            raw = params.row.get(col, "")
            if "\n" in raw or "\r" in raw:
                errors.append(f"{col} contains newline characters.")
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    errors.append(f"{col} must parse to a JSON array.")
            except Exception as exc:
                errors.append(f"{col} invalid JSON: {exc}")

    return ValidateOutputSchemaOutput(
        valid=len(errors) == 0,
        errors=errors,
        columns=list(OUTPUT_CSV_COLUMNS),
        source_ids=dedupe_source_ids(cid),
    )
