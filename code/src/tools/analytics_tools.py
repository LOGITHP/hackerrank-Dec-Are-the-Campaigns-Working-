"""Category 8: Deterministic Analytics & Financial Evaluation tools (12 tools)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, model_validator

from data_foundation.normalizer import to_decimal
from src.analytics import (
    analyze_ad_and_scope_performance,
    compute_click_to_outcome_rate_pct,
    compute_ctr_pct,
    compute_marginal_outcome_value_impact,
    compute_max_secondary_failures_tolerated,
    compute_net_value,
    compute_net_value_per_dollar,
    compute_secondary_rate_pct,
    evaluate_campaign_financials,
    resolve_effective_unit_value_usd,
)
from src.data.canonical_models import Allocation
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    registered_tool,
)


class BuildEvidencePackageInput(CaseToolInput):
    force_sync: bool = False


class BuildEvidencePackageOutput(ToolOutputBase):
    case_id: str
    as_of: str
    sync_status: str
    evidence_package: dict[str, Any]


class CalculateMetricStatisticsOutput(ToolOutputBase):
    case_id: str
    delivery_metrics: list[dict[str, Any]] = Field(default_factory=list)
    variant_metrics: list[dict[str, Any]] = Field(default_factory=list)


class CalculateConversionRatesOutput(ToolOutputBase):
    case_id: str
    conversion_rates: list[dict[str, Any]] = Field(default_factory=list)


class CalculateAdPerformanceInput(CaseToolInput):
    ad_id: str | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class CalculateAdPerformanceOutput(ToolOutputBase):
    case_id: str
    objective: str
    ad_performance: list[dict[str, Any]] = Field(default_factory=list)
    recommended_candidates: list[dict[str, Any]] = Field(default_factory=list)


class CalculateScopePerformanceInput(CaseToolInput):
    scope_id: str | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class CalculateScopePerformanceOutput(ToolOutputBase):
    case_id: str
    scope_performance: list[dict[str, Any]] = Field(default_factory=list)
    blocked_or_excluded_notes: list[str] = Field(default_factory=list)


class CalculateCreativePerformanceOutput(ToolOutputBase):
    case_id: str
    creative_performance: list[dict[str, Any]] = Field(default_factory=list)


class CalculateABTestPerformanceInput(CaseToolInput):
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class CalculateABTestPerformanceOutput(ToolOutputBase):
    case_id: str
    ab_statistical_results: list[dict[str, Any]] = Field(default_factory=list)


class CalculateNetValueInput(BaseModel):
    case_id: str | None = None
    outcomes: int | None = None
    unit_value_usd: Decimal | float | str | None = None
    spend_usd: Decimal | float | str | None = None
    incentive_cost_usd: Decimal | float | str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_inputs(self) -> CalculateNetValueInput:
        has_direct = (
            self.outcomes is not None
            and self.unit_value_usd is not None
            and self.spend_usd is not None
        )
        if (not self.case_id or not self.case_id.strip()) and not has_direct:
            raise ValueError("Provide 'case_id' or ('outcomes', 'unit_value_usd', 'spend_usd').")
        return self


class CalculateNetValueOutput(ToolOutputBase):
    net_value_usd: str | None = None
    net_value_per_dollar: str | None = None
    variant_net_values: list[dict[str, Any]] = Field(default_factory=list)


class CalculateAdContributionInput(CaseToolInput):
    ad_id: str | None = None


class CalculateAdContributionOutput(ToolOutputBase):
    case_id: str
    ad_contributions: list[dict[str, Any]] = Field(default_factory=list)


class CalculateCampaignCostsInput(CaseToolInput):
    planned_rollout_spend_usd: Decimal | float | str | None = None


class CalculateCampaignCostsOutput(ToolOutputBase):
    case_id: str
    historical_total_spend_usd: str
    financial_evaluation: dict[str, Any]


class CalculateReservationPriceOutput(ToolOutputBase):
    case_id: str
    is_reservation_alternative_mode: bool
    has_indivisible_blocks: bool
    reservation_options: list[dict[str, Any]] = Field(default_factory=list)
    recommended_winner: dict[str, Any] | None = None


class CalculateAllocationValueInput(CaseToolInput):
    allocations: list[dict[str, Any]] = Field(default_factory=list)


class CalculateAllocationValueOutput(ToolOutputBase):
    case_id: str
    objective: str
    budget_usd: str
    total_allocated_usd: str
    unallocated_budget_usd: str
    projected_outcomes: float
    projected_net_value_usd: str | None = None
    line_items: list[dict[str, Any]] = Field(default_factory=list)


@registered_tool(
    name="build_evidence_package",
    category="analytics",
    description="Execute the deterministic data-foundation pipeline for one case_id and return CaseEvidencePackage.",
    input_schema=BuildEvidencePackageInput,
    output_schema=BuildEvidencePackageOutput,
)
def build_evidence_package(params: BuildEvidencePackageInput) -> BuildEvidencePackageOutput:
    pkg = load_case_package(
        params.case_id,
        dataset_dir=params.dataset_dir,
        cache_dir=params.cache_dir,
        force_sync=params.force_sync,
    )
    return BuildEvidencePackageOutput(
        case_id=pkg.case_id,
        as_of=pkg.as_of,
        sync_status=pkg.sync_status,
        evidence_package=pkg.model_dump(mode="json"),
        source_ids=dedupe_source_ids(pkg.case_id, pkg.evidence_refs_index.keys()),
    )


@registered_tool(
    name="calculate_metric_statistics",
    category="analytics",
    description="Compute exact Decimal delivery and variant-scope metrics (spend, CPO, CTR, CPC, CPM, outcomes).",
    input_schema=CaseToolInput,
    output_schema=CalculateMetricStatisticsOutput,
)
def calculate_metric_statistics(params: CaseToolInput) -> CalculateMetricStatisticsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    return CalculateMetricStatisticsOutput(
        case_id=pkg.case_id,
        delivery_metrics=dump_models(perf.delivery_metrics),
        variant_metrics=dump_models(perf.variant_metrics),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [d.delivery_id for d in pkg.deliveries],
            [s.scope_id for s in pkg.eligible_scopes],
        ),
        warnings=list(perf.blocked_or_excluded_notes),
    )


@registered_tool(
    name="calculate_conversion_rates",
    category="analytics",
    description="Compute CTR, click-to-outcome conversion rate, secondary rate, and max failures tolerated.",
    input_schema=CaseToolInput,
    output_schema=CalculateConversionRatesOutput,
)
def calculate_conversion_rates(params: CaseToolInput) -> CalculateConversionRatesOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    rates: list[dict[str, Any]] = []
    for v in perf.variant_metrics:
        ctr = (
            compute_ctr_pct(v.total_clicks, v.total_impressions)
            if (v.total_clicks is not None and v.total_impressions is not None)
            else v.ctr_pct
        )
        click_to_out = (
            compute_click_to_outcome_rate_pct(v.total_qualifying_outcomes, v.total_clicks)
            if (v.total_clicks is not None)
            else v.click_to_outcome_rate_pct
        )
        sec_rate = (
            compute_secondary_rate_pct(v.secondary_numerator, v.secondary_denominator)
            if v.secondary_status == "confirmed"
            else None
        )
        max_tol = compute_max_secondary_failures_tolerated(
            v.secondary_denominator,
            pkg.request.secondary_operator,
            pkg.request.secondary_limit_pct,
        )
        rates.append(
            {
                "scope_id": v.scope_id,
                "ad_id": v.ad_id,
                "ctr_pct": str(ctr) if ctr is not None else None,
                "click_to_outcome_rate_pct": str(click_to_out) if click_to_out is not None else None,
                "outcomes_per_dollar": str(v.outcomes_per_dollar)
                if v.outcomes_per_dollar is not None
                else None,
                "secondary_rate_pct": str(sec_rate) if sec_rate is not None else None,
                "max_secondary_failures_tolerated": max_tol,
            }
        )
    return CalculateConversionRatesOutput(
        case_id=pkg.case_id,
        conversion_rates=rates,
        source_ids=dedupe_source_ids(pkg.case_id, [d.delivery_id for d in pkg.deliveries]),
    )


@registered_tool(
    name="calculate_ad_performance",
    category="analytics",
    description="Compute and rank variant performance across ads for a case_id (optionally filtered to one ad_id).",
    input_schema=CalculateAdPerformanceInput,
    output_schema=CalculateAdPerformanceOutput,
)
def calculate_ad_performance(params: CalculateAdPerformanceInput) -> CalculateAdPerformanceOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg, alpha=params.alpha)
    variants = perf.variant_metrics
    if params.ad_id:
        variants = [v for v in variants if v.ad_id == params.ad_id]
    return CalculateAdPerformanceOutput(
        case_id=pkg.case_id,
        objective=pkg.request.objective,
        ad_performance=dump_models(variants),
        recommended_candidates=dump_models(perf.recommended_rollout_candidates),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [v.ad_id for v in variants],
            [v.scope_id for v in variants],
        ),
    )


@registered_tool(
    name="calculate_scope_performance",
    category="analytics",
    description="Compute performance metrics and exclusion diagnostics grouped by scope_id.",
    input_schema=CalculateScopePerformanceInput,
    output_schema=CalculateScopePerformanceOutput,
)
def calculate_scope_performance(
    params: CalculateScopePerformanceInput,
) -> CalculateScopePerformanceOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg, alpha=params.alpha)
    variants = perf.variant_metrics
    if params.scope_id:
        variants = [v for v in variants if v.scope_id == params.scope_id]
    return CalculateScopePerformanceOutput(
        case_id=pkg.case_id,
        scope_performance=dump_models(variants),
        blocked_or_excluded_notes=list(perf.blocked_or_excluded_notes),
        source_ids=dedupe_source_ids(pkg.case_id, [v.scope_id for v in variants]),
    )


@registered_tool(
    name="calculate_creative_performance",
    category="analytics",
    description="Join variant performance metrics with ad catalog creative attributes (copy, CTA, media type, carousel).",
    input_schema=CaseToolInput,
    output_schema=CalculateCreativePerformanceOutput,
)
def calculate_creative_performance(params: CaseToolInput) -> CalculateCreativePerformanceOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    ad_map = {a.ad_id: a for a in pkg.campaign_ads}
    rows: list[dict[str, Any]] = []
    for v in perf.variant_metrics:
        ad = ad_map.get(v.ad_id)
        rows.append(
            {
                "scope_id": v.scope_id,
                "ad_id": v.ad_id,
                "brand": ad.norm_brand if ad else None,
                "has_ad_copy": ad.has_ad_copy if ad else False,
                "has_cta": ad.has_cta if ad else False,
                "cta": ad.norm_cta if ad else None,
                "media_status": ad.media_status if ad else "unknown",
                "is_carousel": ad.is_carousel if ad else False,
                "media_asset_count": len(ad.media_assets) if ad else 0,
                "primary_metric_name": v.primary_metric_name,
                "primary_metric_value": str(v.primary_metric_value)
                if v.primary_metric_value is not None
                else None,
                "primary_status": v.primary_status,
                "secondary_rate_pct": str(v.secondary_rate_pct)
                if v.secondary_rate_pct is not None
                else None,
                "secondary_meets_limit": v.secondary_meets_limit,
                "ctr_pct": str(v.ctr_pct) if v.ctr_pct is not None else None,
            }
        )
    return CalculateCreativePerformanceOutput(
        case_id=pkg.case_id,
        creative_performance=rows,
        source_ids=dedupe_source_ids(pkg.case_id, [r["ad_id"] for r in rows]),
    )


@registered_tool(
    name="calculate_ab_test_performance",
    category="analytics",
    description="Run SciPy/Statsmodels statistical evaluation across all completed A/B tests for a case.",
    input_schema=CalculateABTestPerformanceInput,
    output_schema=CalculateABTestPerformanceOutput,
)
def calculate_ab_test_performance(
    params: CalculateABTestPerformanceInput,
) -> CalculateABTestPerformanceOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg, alpha=params.alpha)
    return CalculateABTestPerformanceOutput(
        case_id=pkg.case_id,
        ab_statistical_results=dump_models(perf.ab_statistical_results),
        source_ids=dedupe_source_ids(
            pkg.case_id, [ab.comparison_id for ab in perf.ab_statistical_results]
        ),
    )


@registered_tool(
    name="calculate_net_value",
    category="analytics",
    description="Compute exact Decimal net value and net value per dollar directly or across all case variants.",
    input_schema=CalculateNetValueInput,
    output_schema=CalculateNetValueOutput,
)
def calculate_net_value(params: CalculateNetValueInput) -> CalculateNetValueOutput:
    if params.outcomes is not None and params.unit_value_usd is not None and params.spend_usd is not None:
        u_val = to_decimal(params.unit_value_usd, field_name="unit_value_usd") or Decimal("0")
        s_val = to_decimal(params.spend_usd, field_name="spend_usd") or Decimal("0")
        inc_val = (
            to_decimal(params.incentive_cost_usd, field_name="incentive_cost_usd")
            if params.incentive_cost_usd is not None
            else None
        )
        nv = compute_net_value(params.outcomes, u_val, s_val, inc_val)
        nv_per_d = compute_net_value_per_dollar(nv, s_val)
        return CalculateNetValueOutput(
            net_value_usd=str(nv),
            net_value_per_dollar=str(nv_per_d) if nv_per_d is not None else None,
            source_ids=dedupe_source_ids(params.case_id),
        )

    assert params.case_id is not None
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    fin = evaluate_campaign_financials(pkg)
    items = [
        {
            "scope_id": ev.scope_id,
            "ad_id": ev.ad_id,
            "unit_value_used_usd": str(ev.unit_value_used_usd)
            if ev.unit_value_used_usd is not None
            else None,
            "net_unit_value_usd": str(ev.net_unit_value_usd)
            if ev.net_unit_value_usd is not None
            else None,
            "observed_net_value_usd": str(ev.observed_net_value_usd)
            if ev.observed_net_value_usd is not None
            else None,
            "observed_net_value_per_dollar": str(ev.observed_net_value_per_dollar)
            if ev.observed_net_value_per_dollar is not None
            else None,
            "projected_net_value_usd": str(ev.projected_net_value_usd)
            if ev.projected_net_value_usd is not None
            else None,
        }
        for ev in fin.variant_evaluations
    ]
    return CalculateNetValueOutput(
        variant_net_values=items,
        source_ids=dedupe_source_ids(pkg.case_id, fin.applied_rule_ids),
        warnings=list(fin.warnings),
    )


@registered_tool(
    name="calculate_ad_contribution",
    category="analytics",
    description="Resolve effective per-ad unit value, incentive deduction, and marginal outcome contribution as_of.",
    input_schema=CalculateAdContributionInput,
    output_schema=CalculateAdContributionOutput,
)
def calculate_ad_contribution(params: CalculateAdContributionInput) -> CalculateAdContributionOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    limits_by_ad: dict[str, list] = {}
    for d in pkg.deliveries:
        for lim in (d.active_ad_limit, *d.upcoming_ad_limits):
            if lim is not None:
                limits_by_ad.setdefault(lim.ad_id, []).append(lim)

    ad_ids = [params.ad_id] if params.ad_id else sorted({a.ad_id for a in pkg.campaign_ads})
    contribs: list[dict[str, Any]] = []
    warnings: list[str] = []
    for aid in ad_ids:
        unit_val, warn = resolve_effective_unit_value_usd(
            ad_id=aid,
            request=pkg.request,
            instructions=pkg.instructions,
            active_limits=limits_by_ad.get(aid),
        )
        if warn:
            warnings.append(warn)
        marginal = compute_marginal_outcome_value_impact(unit_val, pkg.request.incentive_cost_usd)
        contribs.append(
            {
                "ad_id": aid,
                "effective_unit_value_usd": str(unit_val) if unit_val is not None else None,
                "incentive_cost_usd": str(pkg.request.incentive_cost_usd)
                if pkg.request.incentive_cost_usd is not None
                else None,
                "net_contribution_per_outcome_usd": str(marginal) if marginal is not None else None,
            }
        )
    return CalculateAdContributionOutput(
        case_id=pkg.case_id,
        ad_contributions=contribs,
        source_ids=dedupe_source_ids(pkg.case_id, ad_ids),
        warnings=warnings,
    )


@registered_tool(
    name="calculate_campaign_costs",
    category="analytics",
    description="Evaluate campaign budget, historical spend, test slot costs, shared caps, and fixed options.",
    input_schema=CalculateCampaignCostsInput,
    output_schema=CalculateCampaignCostsOutput,
)
def calculate_campaign_costs(params: CalculateCampaignCostsInput) -> CalculateCampaignCostsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    planned = (
        to_decimal(params.planned_rollout_spend_usd, field_name="planned_rollout_spend_usd")
        if params.planned_rollout_spend_usd is not None
        else None
    )
    fin = evaluate_campaign_financials(pkg, planned_rollout_spend_usd=planned)
    hist_spend = sum((d.spend_usd for d in pkg.deliveries), Decimal("0"))
    return CalculateCampaignCostsOutput(
        case_id=pkg.case_id,
        historical_total_spend_usd=str(hist_spend),
        financial_evaluation=fin.model_dump(mode="json"),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [d.delivery_id for d in pkg.deliveries],
            [s.source_limit_id for s in fin.test_slot_evaluations if s.source_limit_id],
        ),
        warnings=list(fin.warnings),
    )


@registered_tool(
    name="calculate_reservation_price",
    category="analytics",
    description="Evaluate full-budget reservation alternatives and indivisible block prices with floor outcome projection.",
    input_schema=CaseToolInput,
    output_schema=CalculateReservationPriceOutput,
)
def calculate_reservation_price(params: CaseToolInput) -> CalculateReservationPriceOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    fin = evaluate_campaign_financials(pkg)
    options = [
        ev.model_dump(mode="json")
        for ev in fin.variant_evaluations
        if ev.is_reservation_alternative or ev.is_indivisible_block
    ]
    return CalculateReservationPriceOutput(
        case_id=pkg.case_id,
        is_reservation_alternative_mode=fin.is_reservation_alternative_mode,
        has_indivisible_blocks=fin.has_indivisible_blocks,
        reservation_options=options,
        recommended_winner=fin.recommended_mutually_exclusive_winner.model_dump(mode="json")
        if fin.recommended_mutually_exclusive_winner
        else None,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [d.active_ad_limit.limit_id for d in pkg.deliveries if d.active_ad_limit],
        ),
    )


@registered_tool(
    name="calculate_allocation_value",
    category="analytics",
    description="Compute projected outcomes, net value, and unallocated budget for a candidate allocation list.",
    input_schema=CalculateAllocationValueInput,
    output_schema=CalculateAllocationValueOutput,
)
def calculate_allocation_value(
    params: CalculateAllocationValueInput,
) -> CalculateAllocationValueOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    perf = analyze_ad_and_scope_performance(pkg)
    v_map = {(v.scope_id, v.ad_id): v for v in perf.variant_metrics}
    fin_map = {
        (ev.scope_id, ev.ad_id): ev for ev in perf.financial_evaluation.variant_evaluations
    }

    parsed_allocs = [Allocation.model_validate(a) for a in params.allocations]
    total_alloc = sum((a.allocation_usd for a in parsed_allocs), Decimal("0"))
    unallocated = max(Decimal("0"), pkg.request.budget_usd - total_alloc)

    proj_outcomes = 0.0
    proj_net_total = Decimal("0")
    has_net = False
    items: list[dict[str, Any]] = []

    for a in parsed_allocs:
        key = (a.scope_id, a.ad_variant_id)
        v = v_map.get(key)
        fin_v = fin_map.get(key)
        est_out = 0.0
        est_net: Decimal | None = None
        if v is not None and v.total_spend_usd and v.total_spend_usd > Decimal("0") and v.total_qualifying_outcomes is not None:
            est_out = float((a.allocation_usd * Decimal(v.total_qualifying_outcomes)) / v.total_spend_usd)
            proj_outcomes += est_out
        if fin_v is not None and fin_v.observed_net_value_per_dollar is not None:
            est_net = (a.allocation_usd * fin_v.observed_net_value_per_dollar).quantize(Decimal("0.01"))
            proj_net_total += est_net
            has_net = True
        items.append(
            {
                "scope_id": a.scope_id,
                "ad_variant_id": a.ad_variant_id,
                "allocation_usd": str(a.allocation_usd),
                "projected_outcomes": round(est_out, 2),
                "projected_net_value_usd": str(est_net) if est_net is not None else None,
            }
        )

    return CalculateAllocationValueOutput(
        case_id=pkg.case_id,
        objective=pkg.request.objective,
        budget_usd=str(pkg.request.budget_usd),
        total_allocated_usd=str(total_alloc),
        unallocated_budget_usd=str(unallocated),
        projected_outcomes=round(proj_outcomes, 2),
        projected_net_value_usd=str(proj_net_total) if has_net else None,
        line_items=items,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [a.scope_id for a in parsed_allocs],
            [a.ad_variant_id for a in parsed_allocs],
        ),
    )
