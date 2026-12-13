"""Deterministic Decimal metric calculations for deliveries and (scope, ad) variants."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from data_foundation.models import (
    ActiveAdLimitRecord,
    DeliveryEvidenceRecord,
    QuestionInstructions,
    RequestRecord,
    VariantScopeSummary,
)

MetricStatus = Literal["confirmed", "pending", "unavailable"]
PoolabilityStatus = Literal["single_delivery", "poolable", "not_poolable"]


def round_decimal(value: Decimal, places: str = "0.01") -> Decimal:
    """Round a Decimal deterministically using standard half-up rounding."""
    return value.quantize(Decimal(places), rounding=ROUND_HALF_UP)


def floor_decimal_int(value: Decimal) -> int:
    """Floor a Decimal deterministically to an integer."""
    return int(value.to_integral_value(rounding=ROUND_FLOOR))


def compute_cost_per_outcome(spend_usd: Decimal, outcomes: int | None) -> Decimal | None:
    """Return rounded USD cost per qualifying outcome, or None when outcomes <= 0."""
    if outcomes is None or outcomes <= 0 or spend_usd < Decimal("0"):
        return None
    return round_decimal(spend_usd / Decimal(outcomes))


def compute_outcomes_per_dollar(spend_usd: Decimal, outcomes: int | None) -> Decimal | None:
    """Return qualifying outcomes per USD of spend rounded to 4 decimal places."""
    if outcomes is None or outcomes < 0 or spend_usd <= Decimal("0"):
        return None
    return round_decimal(Decimal(outcomes) / spend_usd, places="0.0001")


def compute_ctr_pct(clicks: int, impressions: int) -> Decimal | None:
    """Return click-through rate percentage (0-100), or None if impressions <= 0."""
    if impressions <= 0 or clicks < 0:
        return None
    return round_decimal((Decimal(clicks) / Decimal(impressions)) * Decimal("100"))


def compute_cpc_usd(spend_usd: Decimal, clicks: int) -> Decimal | None:
    """Return cost per click in USD, or None if clicks <= 0."""
    if clicks <= 0 or spend_usd < Decimal("0"):
        return None
    return round_decimal(spend_usd / Decimal(clicks))


def compute_cpm_usd(spend_usd: Decimal, impressions: int) -> Decimal | None:
    """Return cost per mille (1,000 impressions) in USD, or None if impressions <= 0."""
    if impressions <= 0 or spend_usd < Decimal("0"):
        return None
    return round_decimal((spend_usd / Decimal(impressions)) * Decimal("1000"))


def compute_click_to_outcome_rate_pct(outcomes: int | None, clicks: int) -> Decimal | None:
    """Return conversion percentage from clicks to qualifying outcomes."""
    if outcomes is None or outcomes < 0 or clicks <= 0:
        return None
    return round_decimal((Decimal(outcomes) / Decimal(clicks)) * Decimal("100"))


def compute_secondary_rate_pct(numerator: int | None, denominator: int | None) -> Decimal | None:
    """Return secondary metric percentage (0-100) from exact integer counts."""
    if numerator is None or denominator is None or denominator <= 0 or numerator < 0:
        return None
    return round_decimal((Decimal(numerator) / Decimal(denominator)) * Decimal("100"))


def evaluate_secondary_limit(
    rate_pct: Decimal | None,
    operator: Literal["<=", ">="],
    limit_pct: Decimal,
) -> bool | None:
    """Check whether a secondary rate satisfies the client's secondary limit."""
    if rate_pct is None:
        return None
    if operator == "<=":
        return rate_pct <= limit_pct
    return rate_pct >= limit_pct


def compute_max_secondary_failures_tolerated(
    denominator: int | None,
    operator: Literal["<=", ">="],
    limit_pct: Decimal,
) -> int | None:
    """Return maximum integer numerator count allowed for a reviewed cohort under a '<=' cap."""
    if denominator is None or denominator <= 0 or operator != "<=":
        return None
    raw_max = (Decimal(denominator) * limit_pct) / Decimal("100")
    return floor_decimal_int(raw_max)


def resolve_effective_unit_value_usd(
    *,
    ad_id: str,
    request: RequestRecord,
    instructions: QuestionInstructions | None = None,
    active_limits: Sequence[ActiveAdLimitRecord] | None = None,
) -> tuple[Decimal | None, str | None]:
    """Resolve effective per-outcome unit value USD and enforce effective_on/reported_on <= as_of."""
    eff_on = instructions.signed_terms_effective_on if instructions is not None else None

    if instructions is not None and ad_id in instructions.per_ad_unit_value_usd:
        if eff_on is not None and eff_on > request.as_of:
            return (
                None,
                f"Per-ad unit value for {ad_id} effective on {eff_on} > as_of={request.as_of}; excluded.",
            )
        return instructions.per_ad_unit_value_usd[ad_id], None

    matching_limits = [
        lim
        for lim in (active_limits or ())
        if lim.ad_id == ad_id and lim.signed_contribution_per_order_usd is not None
    ]
    if matching_limits:
        valid_limits = [
            lim
            for lim in matching_limits
            if lim.is_effective_at_cutoff
            and lim.effective_on <= request.as_of
            and lim.reported_on <= request.as_of
        ]
        if not valid_limits:
            latest = max(matching_limits, key=lambda x: (x.effective_on, x.reported_on))
            return (
                None,
                f"Signed contribution for {ad_id} in {latest.limit_id} not effective at as_of={request.as_of} "
                f"(effective_on={latest.effective_on}, reported_on={latest.reported_on}); excluded.",
            )
        chosen_lim = max(valid_limits, key=lambda x: (x.effective_on, x.reported_on, x.limit_id))
        if eff_on is not None and eff_on > request.as_of:
            return (
                None,
                f"Signed contribution terms for {ad_id} effective on {eff_on} > as_of={request.as_of}; excluded.",
            )
        return chosen_lim.signed_contribution_per_order_usd, None

    if instructions is not None and ad_id in instructions.signed_contribution_per_order_usd:
        if eff_on is not None and eff_on > request.as_of:
            return (
                None,
                f"Signed contribution for {ad_id} effective on {eff_on} > as_of={request.as_of}; excluded.",
            )
        return instructions.signed_contribution_per_order_usd[ad_id], None

    return request.outcome_value_usd, None


def compute_net_value(
    outcomes: int,
    unit_value_usd: Decimal,
    spend_usd: Decimal,
    incentive_cost_usd: Decimal | None = None,
) -> Decimal:
    """Compute exact Decimal net value = outcomes * (unit_value - incentive_cost) - spend."""
    net_unit = unit_value_usd - (incentive_cost_usd or Decimal("0"))
    return round_decimal(Decimal(outcomes) * net_unit - spend_usd)


def compute_net_value_per_dollar(net_value_usd: Decimal, spend_usd: Decimal) -> Decimal | None:
    """Compute net contribution per dollar of observed ad spend."""
    if spend_usd <= Decimal("0"):
        return None
    return round_decimal(net_value_usd / spend_usd)


def compute_marginal_outcome_value_impact(
    unit_value_usd: Decimal | None,
    incentive_cost_usd: Decimal | None = None,
) -> Decimal | None:
    """Return net contribution impact per single qualifying outcome reversal or gain."""
    if unit_value_usd is None:
        return None
    return round_decimal(unit_value_usd - (incentive_cost_usd or Decimal("0")))


class DeliveryMetricSnapshot(BaseModel):
    """Complete deterministic Decimal metric snapshot for a single delivery."""

    model_config = ConfigDict(frozen=True)

    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    spend_usd: Decimal
    ctr_pct: Decimal | None = None
    cpc_usd: Decimal | None = None
    cpm_usd: Decimal | None = None
    qualifying_outcomes: int | None = None
    outcome_status: MetricStatus
    cost_per_outcome_usd: Decimal | None = None
    outcomes_per_dollar: Decimal | None = None
    click_to_outcome_rate_pct: Decimal | None = None
    secondary_metric_name: str
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: Decimal | None = None
    secondary_status: MetricStatus
    secondary_meets_limit: bool | None = None
    max_secondary_failures_tolerated: int | None = None
    unit_value_used_usd: Decimal | None = None
    incentive_cost_used_usd: Decimal | None = None
    net_value_usd: Decimal | None = None
    net_value_per_dollar: Decimal | None = None
    warnings: list[str] = Field(default_factory=list)


class VariantMetricSnapshot(BaseModel):
    """Aggregated deterministic Decimal metric snapshot for one (scope_id, ad_id) variant."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    ad_id: str
    delivery_ids: list[str]
    delivery_count: int
    poolability_status: PoolabilityStatus
    pooling_reason: str | None = None
    metrics_blocked_by_pooling: bool = False
    eligible_scope: bool = True
    bookable: bool = True
    non_bookable_reasons: list[str] = Field(default_factory=list)
    effective_max_spend_usd: Decimal | None = None
    is_indivisible_block: bool = False
    indivisible_block_price_usd: Decimal | None = None
    remaining_capacity: int | None = None
    total_impressions: int | None = None
    total_clicks: int | None = None
    total_spend_usd: Decimal | None = None
    ctr_pct: Decimal | None = None
    cpc_usd: Decimal | None = None
    cpm_usd: Decimal | None = None
    total_qualifying_outcomes: int | None = None
    click_to_outcome_rate_pct: Decimal | None = None
    cost_per_outcome_usd: Decimal | None = None
    outcomes_per_dollar: Decimal | None = None
    primary_metric_name: str
    primary_metric_value: Decimal | None = None
    primary_metric_unit: str
    primary_status: MetricStatus
    secondary_metric_name: str
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: Decimal | None = None
    secondary_status: MetricStatus
    secondary_meets_limit: bool | None = None
    max_secondary_failures_tolerated: int | None = None
    unit_value_used_usd: Decimal | None = None
    incentive_cost_used_usd: Decimal | None = None
    marginal_outcome_value_usd: Decimal | None = None
    net_value_usd: Decimal | None = None
    net_value_per_dollar: Decimal | None = None
    warnings: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _primary_meta(objective: str) -> tuple[str, str]:
    if objective == "cost_per_outcome":
        return "cost_per_outcome", "USD"
    if objective == "max_confirmed_outcomes":
        return "max_confirmed_outcomes", "count"
    return "net_value", "USD"


def compute_delivery_metrics(
    delivery: DeliveryEvidenceRecord,
    request: RequestRecord,
    instructions: QuestionInstructions | None = None,
) -> DeliveryMetricSnapshot:
    """Compute all deterministic Decimal metrics for a single DeliveryEvidenceRecord."""
    out_snap = delivery.target_outcome
    outcomes = out_snap.count if (out_snap is not None and out_snap.status == "confirmed") else None
    out_status: MetricStatus = out_snap.status if out_snap is not None else "unavailable"

    sec_snap = delivery.target_secondary
    sec_num = sec_snap.numerator if sec_snap is not None else None
    sec_den = sec_snap.denominator if sec_snap is not None else None
    sec_status: MetricStatus = sec_snap.status if sec_snap is not None else "unavailable"
    sec_rate = (
        compute_secondary_rate_pct(sec_num, sec_den)
        if sec_status == "confirmed"
        else None
    )
    sec_meets = evaluate_secondary_limit(
        sec_rate, request.secondary_operator, request.secondary_limit_pct
    )
    max_tol = compute_max_secondary_failures_tolerated(
        sec_den, request.secondary_operator, request.secondary_limit_pct
    )

    deliv_limits = [
        lim
        for lim in (delivery.active_ad_limit, *delivery.upcoming_ad_limits)
        if lim is not None
    ]
    unit_val, unit_warn = resolve_effective_unit_value_usd(
        ad_id=delivery.ad_id,
        request=request,
        instructions=instructions,
        active_limits=deliv_limits,
    )
    warnings = [unit_warn] if unit_warn else []
    inc_cost = request.incentive_cost_usd
    net_val = (
        compute_net_value(outcomes, unit_val, delivery.spend_usd, inc_cost)
        if (outcomes is not None and unit_val is not None)
        else None
    )
    net_per_dollar = (
        compute_net_value_per_dollar(net_val, delivery.spend_usd)
        if net_val is not None
        else None
    )

    return DeliveryMetricSnapshot(
        delivery_id=delivery.delivery_id,
        scope_id=delivery.scope_id,
        ad_id=delivery.ad_id,
        delivery_date=delivery.delivery_date,
        impressions=delivery.impressions,
        clicks=delivery.clicks,
        spend_usd=delivery.spend_usd,
        ctr_pct=compute_ctr_pct(delivery.clicks, delivery.impressions),
        cpc_usd=compute_cpc_usd(delivery.spend_usd, delivery.clicks),
        cpm_usd=compute_cpm_usd(delivery.spend_usd, delivery.impressions),
        qualifying_outcomes=outcomes,
        outcome_status=out_status,
        cost_per_outcome_usd=compute_cost_per_outcome(delivery.spend_usd, outcomes),
        outcomes_per_dollar=compute_outcomes_per_dollar(delivery.spend_usd, outcomes),
        click_to_outcome_rate_pct=compute_click_to_outcome_rate_pct(outcomes, delivery.clicks),
        secondary_metric_name=request.secondary_metric,
        secondary_numerator=sec_num,
        secondary_denominator=sec_den,
        secondary_rate_pct=sec_rate,
        secondary_status=sec_status,
        secondary_meets_limit=sec_meets,
        max_secondary_failures_tolerated=max_tol,
        unit_value_used_usd=unit_val,
        incentive_cost_used_usd=inc_cost,
        net_value_usd=net_val,
        net_value_per_dollar=net_per_dollar,
        warnings=warnings,
    )


def compute_variant_scope_metrics(
    *,
    deliveries: list[DeliveryEvidenceRecord],
    request: RequestRecord,
    instructions: QuestionInstructions | None = None,
    poolability_status: PoolabilityStatus = "single_delivery",
    pooling_reason: str | None = None,
    summary_hint: VariantScopeSummary | None = None,
) -> VariantMetricSnapshot:
    """Aggregate deterministic Decimal metrics for a (scope_id, ad_id) delivery group.

    Strictly refuses aggregation if ``poolability_status == "not_poolable"``.
    """
    if not deliveries:
        raise ValueError("deliveries must contain at least one DeliveryEvidenceRecord")

    scope_id = deliveries[0].scope_id
    ad_id = deliveries[0].ad_id
    dids = [d.delivery_id for d in deliveries]
    primary_name, primary_unit = _primary_meta(request.objective)
    warnings: list[str] = []

    group_limits = [
        lim
        for d in deliveries
        for lim in (d.active_ad_limit, *d.upcoming_ad_limits)
        if lim is not None
    ]
    unit_val, unit_warn = resolve_effective_unit_value_usd(
        ad_id=ad_id,
        request=request,
        instructions=instructions,
        active_limits=group_limits,
    )
    if unit_warn:
        warnings.append(unit_warn)
    inc_cost = request.incentive_cost_usd
    marginal_val = compute_marginal_outcome_value_impact(unit_val, inc_cost)

    elig = summary_hint.eligible_scope if summary_hint is not None else True
    bookable = summary_hint.bookable if summary_hint is not None else True
    non_bookable = list(summary_hint.non_bookable_reasons) if summary_hint is not None else []
    eff_cap = summary_hint.effective_max_spend_usd if summary_hint is not None else None
    is_indiv = summary_hint.is_indivisible_block if summary_hint is not None else False
    indiv_price = summary_hint.indivisible_block_price_usd if summary_hint is not None else None
    rem_cap = summary_hint.remaining_capacity if summary_hint is not None else None

    if poolability_status == "not_poolable":
        warnings.append(
            pooling_reason
            or f"Pooling blocked for ({scope_id}, {ad_id}): non-disjoint multi-delivery block."
        )
        return VariantMetricSnapshot(
            scope_id=scope_id,
            ad_id=ad_id,
            delivery_ids=dids,
            delivery_count=len(dids),
            poolability_status=poolability_status,
            pooling_reason=pooling_reason,
            metrics_blocked_by_pooling=True,
            eligible_scope=elig,
            bookable=bookable,
            non_bookable_reasons=non_bookable,
            effective_max_spend_usd=eff_cap,
            is_indivisible_block=is_indiv,
            indivisible_block_price_usd=indiv_price,
            remaining_capacity=rem_cap,
            primary_metric_name=primary_name,
            primary_metric_unit=primary_unit,
            primary_status="unavailable",
            secondary_metric_name=request.secondary_metric,
            secondary_status="unavailable",
            unit_value_used_usd=unit_val,
            incentive_cost_used_usd=inc_cost,
            marginal_outcome_value_usd=marginal_val,
            warnings=warnings,
        )

    total_impr = sum(d.impressions for d in deliveries)
    total_clicks = sum(d.clicks for d in deliveries)
    total_spend = sum((d.spend_usd for d in deliveries), Decimal("0"))

    outcomes: int | None = None
    primary_status: MetricStatus = "unavailable"
    primary_val: Decimal | None = None
    cpo: Decimal | None = None
    opd: Decimal | None = None
    click_to_out: Decimal | None = None
    net_val: Decimal | None = None
    net_per_dollar: Decimal | None = None

    if all(d.target_outcome and d.target_outcome.status == "confirmed" for d in deliveries):
        outcomes = sum((d.target_outcome.count or 0) for d in deliveries if d.target_outcome)
        primary_status = "confirmed"
        cpo = compute_cost_per_outcome(total_spend, outcomes)
        opd = compute_outcomes_per_dollar(total_spend, outcomes)
        click_to_out = compute_click_to_outcome_rate_pct(outcomes, total_clicks)
        if unit_val is not None:
            net_val = compute_net_value(outcomes, unit_val, total_spend, inc_cost)
            net_per_dollar = compute_net_value_per_dollar(net_val, total_spend)

        if request.objective == "cost_per_outcome":
            primary_val = cpo
            if cpo is None:
                primary_status = "unavailable"
        elif request.objective == "max_confirmed_outcomes":
            primary_val = Decimal(outcomes)
        else:
            primary_val = net_val
            if net_val is None:
                primary_status = "unavailable"
    elif any(d.target_outcome and d.target_outcome.status == "pending" for d in deliveries):
        primary_status = "pending"

    sec_num: int | None = None
    sec_den: int | None = None
    sec_rate: Decimal | None = None
    sec_status: MetricStatus = "unavailable"
    sec_meets: bool | None = None
    max_tol: int | None = None

    if all(d.target_secondary and d.target_secondary.status == "confirmed" for d in deliveries):
        sec_num = sum((d.target_secondary.numerator or 0) for d in deliveries if d.target_secondary)
        sec_den = sum((d.target_secondary.denominator or 0) for d in deliveries if d.target_secondary)
        sec_rate = compute_secondary_rate_pct(sec_num, sec_den)
        if sec_rate is not None:
            sec_status = "confirmed"
            sec_meets = evaluate_secondary_limit(
                sec_rate, request.secondary_operator, request.secondary_limit_pct
            )
            max_tol = compute_max_secondary_failures_tolerated(
                sec_den, request.secondary_operator, request.secondary_limit_pct
            )
    elif any(d.target_secondary and d.target_secondary.status == "pending" for d in deliveries):
        sec_status = "pending"
        # Denominator may still be known on pending reports (e.g., total cohort reviewed so far)
        dens = [
            d.target_secondary.denominator
            for d in deliveries
            if d.target_secondary and d.target_secondary.denominator is not None
        ]
        if len(dens) == len(deliveries):
            sec_den = sum(dens)
            max_tol = compute_max_secondary_failures_tolerated(
                sec_den, request.secondary_operator, request.secondary_limit_pct
            )

    return VariantMetricSnapshot(
        scope_id=scope_id,
        ad_id=ad_id,
        delivery_ids=dids,
        delivery_count=len(dids),
        poolability_status=poolability_status,
        pooling_reason=pooling_reason,
        metrics_blocked_by_pooling=False,
        eligible_scope=elig,
        bookable=bookable,
        non_bookable_reasons=non_bookable,
        effective_max_spend_usd=eff_cap,
        is_indivisible_block=is_indiv,
        indivisible_block_price_usd=indiv_price,
        remaining_capacity=rem_cap,
        total_impressions=total_impr,
        total_clicks=total_clicks,
        total_spend_usd=total_spend,
        ctr_pct=compute_ctr_pct(total_clicks, total_impr),
        cpc_usd=compute_cpc_usd(total_spend, total_clicks),
        cpm_usd=compute_cpm_usd(total_spend, total_impr),
        total_qualifying_outcomes=outcomes,
        click_to_outcome_rate_pct=click_to_out,
        cost_per_outcome_usd=cpo,
        outcomes_per_dollar=opd,
        primary_metric_name=primary_name,
        primary_metric_value=primary_val,
        primary_metric_unit=primary_unit,
        primary_status=primary_status,
        secondary_metric_name=request.secondary_metric,
        secondary_numerator=sec_num,
        secondary_denominator=sec_den,
        secondary_rate_pct=sec_rate,
        secondary_status=sec_status,
        secondary_meets_limit=sec_meets,
        max_secondary_failures_tolerated=max_tol,
        unit_value_used_usd=unit_val,
        incentive_cost_used_usd=inc_cost,
        marginal_outcome_value_usd=marginal_val,
        net_value_usd=net_val,
        net_value_per_dollar=net_per_dollar,
        warnings=warnings,
    )
