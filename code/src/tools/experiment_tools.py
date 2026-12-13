"""Category 6: A/B Experiment & Statistical Testing tools (8 tools)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import Field

from data_foundation.normalizer import to_decimal
from data_foundation.quality_and_pooling import validate_delivery_pooling
from src.analytics.ab_statistics import analyze_ab_comparison_stats
from src.analytics.financial_calculator import evaluate_campaign_financials
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    open_repository,
    registered_tool,
)


class LoadABTestsInput(CaseToolInput):
    include_future: bool = False


class LoadABTestsOutput(ToolOutputBase):
    case_id: str
    as_of: str
    ab_tests: list[dict[str, Any]] = Field(default_factory=list)
    excluded_comparison_ids: list[str] = Field(default_factory=list)


class ComparisonSelectorInput(CaseToolInput):
    comparison_id: str | None = None


class ResolveABTestArmsOutput(ToolOutputBase):
    case_id: str
    comparisons: list[dict[str, Any]] = Field(default_factory=list)


class ValidateRandomizationOutput(ToolOutputBase):
    case_id: str
    validations: list[dict[str, Any]] = Field(default_factory=list)


class ValidateTestComparabilityOutput(ToolOutputBase):
    case_id: str
    comparability_reports: list[dict[str, Any]] = Field(default_factory=list)


class AnalyzeABTestInput(CaseToolInput):
    comparison_id: str | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class AnalyzeABTestOutput(ToolOutputBase):
    case_id: str
    alpha: float
    results: list[dict[str, Any]] = Field(default_factory=list)


class CalculateTestLiftOutput(ToolOutputBase):
    case_id: str
    alpha: float
    lifts: list[dict[str, Any]] = Field(default_factory=list)


class CalculateTestConfidenceOutput(ToolOutputBase):
    case_id: str
    alpha: float
    confidence_reports: list[dict[str, Any]] = Field(default_factory=list)


class EvaluateTestSettlementRulesInput(CaseToolInput):
    planned_rollout_spend_usd: Decimal | float | str | None = None
    result_deadline: str | None = None


class EvaluateTestSettlementRulesOutput(ToolOutputBase):
    case_id: str
    as_of: str
    decision_deadline: str
    available_for_test_usd: str
    estimated_question_test_cost_usd: str | None = None
    question_test_fits_budget: bool | None = None
    test_slot_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    recommended_test_slot: dict[str, Any] | None = None


def _select_comparisons(case_id: str, comparison_id: str | None, dataset_dir: str | None, cache_dir: str | None):
    pkg = load_case_package(case_id, dataset_dir=dataset_dir, cache_dir=cache_dir)
    comps = pkg.ab_comparisons
    if comparison_id:
        comps = [c for c in comps if c.comparison_id == comparison_id]
    return pkg, comps


@registered_tool(
    name="load_ab_tests",
    category="experiment",
    description="Load completed A/B comparisons visible by as_of (excluding future-reported tests by default).",
    input_schema=LoadABTestsInput,
    output_schema=LoadABTestsOutput,
)
def load_ab_tests(params: LoadABTestsInput) -> LoadABTestsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    excluded = [
        ev.source_id
        for ev in pkg.audit_trail
        if ev.code == "future_ab_test_excluded" and ev.source_id
    ]
    tests_out = dump_models(pkg.ab_comparisons)
    if params.include_future:
        with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
            del_ids = [d.delivery_id for d in repo.get_deliveries_for_case(params.case_id)]
            raw_tests = repo.get_ab_tests(del_ids)
        seen = {t["comparison_id"] for t in tests_out}
        for rt in raw_tests:
            if rt.comparison_id not in seen:
                tests_out.append(rt.model_dump(mode="json"))

    return LoadABTestsOutput(
        case_id=pkg.case_id,
        as_of=pkg.as_of,
        ab_tests=tests_out,
        excluded_comparison_ids=dedupe_source_ids(excluded),
        source_ids=dedupe_source_ids(pkg.case_id, [c.comparison_id for c in pkg.ab_comparisons]),
    )


@registered_tool(
    name="resolve_ab_test_arms",
    category="experiment",
    description="Resolve A/B test arms with delivery_ids, ad_ids, assignment methods, and arm-level metrics.",
    input_schema=ComparisonSelectorInput,
    output_schema=ResolveABTestArmsOutput,
)
def resolve_ab_test_arms(params: ComparisonSelectorInput) -> ResolveABTestArmsOutput:
    pkg, comps = _select_comparisons(
        params.case_id, params.comparison_id, params.dataset_dir, params.cache_dir
    )
    return ResolveABTestArmsOutput(
        case_id=pkg.case_id,
        comparisons=dump_models(comps),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [c.comparison_id for c in comps],
            [did for c in comps for arm in c.arms for did in arm.delivery_ids],
        ),
    )


@registered_tool(
    name="validate_randomization",
    category="experiment",
    description="Validate A/B arm assignment methods and poolability to detect confounded/non-disjoint runs.",
    input_schema=ComparisonSelectorInput,
    output_schema=ValidateRandomizationOutput,
)
def validate_randomization(params: ComparisonSelectorInput) -> ValidateRandomizationOutput:
    pkg, comps = _select_comparisons(
        params.case_id, params.comparison_id, params.dataset_dir, params.cache_dir
    )
    validations: list[dict[str, Any]] = []
    for comp in comps:
        arm_checks = []
        for arm in comp.arms:
            status, reason, _ = validate_delivery_pooling(
                delivery_ids=arm.delivery_ids,
                norm_assignment_methods=[arm.norm_assignment_method],
                context_label=f"{comp.comparison_id}.{arm.arm_id}",
            )
            arm_checks.append(
                {
                    "arm_id": arm.arm_id,
                    "norm_assignment_method": arm.norm_assignment_method,
                    "poolability_status": status,
                    "pooling_reason": reason,
                }
            )
        valid_rand = comp.poolability_status != "not_poolable" and all(
            a["poolability_status"] != "not_poolable" for a in arm_checks
        )
        validations.append(
            {
                "comparison_id": comp.comparison_id,
                "valid_randomization": valid_rand,
                "poolability_status": comp.poolability_status,
                "pooling_reason": comp.pooling_reason,
                "arms": arm_checks,
            }
        )
    return ValidateRandomizationOutput(
        case_id=pkg.case_id,
        validations=validations,
        source_ids=dedupe_source_ids(pkg.case_id, [c.comparison_id for c in comps]),
    )


@registered_tool(
    name="validate_test_comparability",
    category="experiment",
    description="Check A/B comparison validity: temporal cutoff, poolability, multi-element confounding, and held_fixed parity.",
    input_schema=ComparisonSelectorInput,
    output_schema=ValidateTestComparabilityOutput,
)
def validate_test_comparability(params: ComparisonSelectorInput) -> ValidateTestComparabilityOutput:
    pkg, comps = _select_comparisons(
        params.case_id, params.comparison_id, params.dataset_dir, params.cache_dir
    )
    reports: list[dict[str, Any]] = []
    for comp in comps:
        stat = analyze_ab_comparison_stats(comp, as_of=pkg.as_of)
        issues = list(stat.warnings)
        held_fixed_vals = {a.norm_held_fixed for a in comp.arms if a.norm_held_fixed}
        if len(held_fixed_vals) > 1:
            issues.append(f"Arms report differing held_fixed conditions: {sorted(held_fixed_vals)}.")
        for arm in comp.arms:
            changed = arm.norm_changed_element or ""
            if any(sep in changed.lower() for sep in (",", " and ", ";", "+")):
                issues.append(f"{arm.arm_id} varies multiple elements ({changed}).")
        reports.append(
            {
                "comparison_id": comp.comparison_id,
                "reported_on": comp.reported_on,
                "valid_for_inference": stat.valid_for_inference and len(held_fixed_vals) <= 1,
                "pooling_blocked": stat.pooling_blocked,
                "temporal_blocked": stat.temporal_blocked,
                "arm_count": len(comp.arms),
                "issues": issues,
            }
        )
    return ValidateTestComparabilityOutput(
        case_id=pkg.case_id,
        comparability_reports=reports,
        source_ids=dedupe_source_ids(pkg.case_id, [c.comparison_id for c in comps]),
    )


@registered_tool(
    name="analyze_ab_test",
    category="experiment",
    description="Run SciPy/Statsmodels Poisson rate-ratio and Fisher/z-test A/B analysis with strict poolability gates.",
    input_schema=AnalyzeABTestInput,
    output_schema=AnalyzeABTestOutput,
)
def analyze_ab_test(params: AnalyzeABTestInput) -> AnalyzeABTestOutput:
    pkg, comps = _select_comparisons(
        params.case_id, params.comparison_id, params.dataset_dir, params.cache_dir
    )
    results = [
        analyze_ab_comparison_stats(c, alpha=params.alpha, as_of=pkg.as_of) for c in comps
    ]
    return AnalyzeABTestOutput(
        case_id=pkg.case_id,
        alpha=params.alpha,
        results=dump_models(results),
        source_ids=dedupe_source_ids(pkg.case_id, [c.comparison_id for c in comps]),
        warnings=[w for r in results for w in r.warnings],
    )


@registered_tool(
    name="calculate_test_lift",
    category="experiment",
    description="Compute A/B arm rate ratios, CPO ratios, and secondary rate differences from statistical results.",
    input_schema=AnalyzeABTestInput,
    output_schema=CalculateTestLiftOutput,
)
def calculate_test_lift(params: AnalyzeABTestInput) -> CalculateTestLiftOutput:
    pkg, comps = _select_comparisons(
        params.case_id, params.comparison_id, params.dataset_dir, params.cache_dir
    )
    lifts: list[dict[str, Any]] = []
    for c in comps:
        stat = analyze_ab_comparison_stats(c, alpha=params.alpha, as_of=pkg.as_of)
        prim = stat.primary_rate_comparison
        sec = stat.secondary_comparison
        rel_lift_pct = (
            round((prim.rate_ratio_arm_b_over_a - 1.0) * 100.0, 2)
            if prim and prim.rate_ratio_arm_b_over_a is not None
            else None
        )
        lifts.append(
            {
                "comparison_id": c.comparison_id,
                "valid_for_inference": stat.valid_for_inference,
                "pooling_blocked": stat.pooling_blocked,
                "primary_rate_ratio_b_over_a": prim.rate_ratio_arm_b_over_a if prim else None,
                "relative_outcome_rate_lift_pct": rel_lift_pct,
                "cpo_ratio_b_over_a": prim.cpo_ratio_arm_b_over_a if prim else None,
                "secondary_rate_diff_b_minus_a_pct": sec.rate_diff_b_minus_a_pct if sec else None,
            }
        )
    return CalculateTestLiftOutput(
        case_id=pkg.case_id,
        alpha=params.alpha,
        lifts=lifts,
        source_ids=dedupe_source_ids(pkg.case_id, [c.comparison_id for c in comps]),
    )


@registered_tool(
    name="calculate_test_confidence",
    category="experiment",
    description="Compute exact p-values, Poisson/Wilson confidence intervals, and statistical significance flags.",
    input_schema=AnalyzeABTestInput,
    output_schema=CalculateTestConfidenceOutput,
)
def calculate_test_confidence(params: AnalyzeABTestInput) -> CalculateTestConfidenceOutput:
    pkg, comps = _select_comparisons(
        params.case_id, params.comparison_id, params.dataset_dir, params.cache_dir
    )
    reports: list[dict[str, Any]] = []
    for c in comps:
        stat = analyze_ab_comparison_stats(c, alpha=params.alpha, as_of=pkg.as_of)
        reports.append(
            {
                "comparison_id": c.comparison_id,
                "valid_for_inference": stat.valid_for_inference,
                "alpha": stat.alpha,
                "primary_rate_comparison": stat.primary_rate_comparison.model_dump(mode="json")
                if stat.primary_rate_comparison
                else None,
                "secondary_comparison": stat.secondary_comparison.model_dump(mode="json")
                if stat.secondary_comparison
                else None,
                "arm_intervals": [
                    {
                        "arm_id": a.arm_id,
                        "cpo_ci_low_usd": a.cpo_ci_low_usd,
                        "cpo_ci_high_usd": a.cpo_ci_high_usd,
                        "secondary_wilson_ci_low_pct": a.secondary_wilson_ci_low_pct,
                        "secondary_wilson_ci_high_pct": a.secondary_wilson_ci_high_pct,
                    }
                    for a in stat.arms
                ],
            }
        )
    return CalculateTestConfidenceOutput(
        case_id=pkg.case_id,
        alpha=params.alpha,
        confidence_reports=reports,
        source_ids=dedupe_source_ids(pkg.case_id, [c.comparison_id for c in comps]),
    )


@registered_tool(
    name="evaluate_test_settlement_rules",
    category="experiment",
    description="Evaluate proposed A/B test cost, recipient capacity, daily throughput, and settlement deadline feasibility.",
    input_schema=EvaluateTestSettlementRulesInput,
    output_schema=EvaluateTestSettlementRulesOutput,
)
def evaluate_test_settlement_rules(
    params: EvaluateTestSettlementRulesInput,
) -> EvaluateTestSettlementRulesOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    planned = (
        to_decimal(params.planned_rollout_spend_usd, field_name="planned_rollout_spend_usd")
        if params.planned_rollout_spend_usd is not None
        else None
    )
    fin = evaluate_campaign_financials(
        pkg,
        planned_rollout_spend_usd=planned,
        result_deadline=params.result_deadline,
    )
    slot_ids = [s.source_limit_id for s in fin.test_slot_evaluations if s.source_limit_id]
    return EvaluateTestSettlementRulesOutput(
        case_id=fin.case_id,
        as_of=fin.as_of,
        decision_deadline=fin.decision_deadline,
        available_for_test_usd=str(fin.available_for_test_usd),
        estimated_question_test_cost_usd=str(fin.estimated_question_test_cost_usd)
        if fin.estimated_question_test_cost_usd is not None
        else None,
        question_test_fits_budget=fin.question_test_fits_budget,
        test_slot_evaluations=dump_models(fin.test_slot_evaluations),
        recommended_test_slot=fin.recommended_test_slot.model_dump(mode="json")
        if fin.recommended_test_slot
        else None,
        source_ids=dedupe_source_ids(pkg.case_id, slot_ids),
        warnings=list(fin.warnings),
    )
