"""End-to-end deterministic performance analyzer combining metrics, A/B stats, and financials."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from data_foundation.models import (
    CaseEvidencePackage,
    DeliveryEvidenceRecord,
    VariantScopeSummary,
)
from src.analytics.ab_statistics import ABStatisticalResult, analyze_ab_comparison_stats
from src.analytics.financial_calculator import (
    FinancialEvaluationResult,
    evaluate_campaign_financials,
)
from src.analytics.metric_calculator import (
    DeliveryMetricSnapshot,
    VariantMetricSnapshot,
    compute_delivery_metrics,
    compute_variant_scope_metrics,
)
from src.data.canonical_models import CampaignRule


class PerformanceSummary(BaseModel):
    """Unified deterministic analytics summary handed to Decision Engine and Agent Tools."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    as_of: str
    decision_deadline: str
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    budget_usd: Decimal
    delivery_metrics: list[DeliveryMetricSnapshot] = Field(default_factory=list)
    variant_metrics: list[VariantMetricSnapshot] = Field(default_factory=list)
    recommended_rollout_candidates: list[VariantMetricSnapshot] = Field(default_factory=list)
    ab_statistical_results: list[ABStatisticalResult] = Field(default_factory=list)
    financial_evaluation: FinancialEvaluationResult
    blocked_or_excluded_notes: list[str] = Field(default_factory=list)

    def to_pandas_dataframe(self) -> pd.DataFrame:
        """Convert variant_metrics into a tabular pandas DataFrame for inspection/tool output."""
        rows: list[dict[str, object]] = []
        for v in self.variant_metrics:
            rows.append(
                {
                    "scope_id": v.scope_id,
                    "ad_id": v.ad_id,
                    "delivery_count": v.delivery_count,
                    "poolability_status": v.poolability_status,
                    "eligible_scope": v.eligible_scope,
                    "bookable": v.bookable,
                    "effective_max_spend_usd": (
                        float(v.effective_max_spend_usd)
                        if v.effective_max_spend_usd is not None
                        else None
                    ),
                    "total_spend_usd": (
                        float(v.total_spend_usd) if v.total_spend_usd is not None else None
                    ),
                    "total_qualifying_outcomes": v.total_qualifying_outcomes,
                    "primary_metric_name": v.primary_metric_name,
                    "primary_metric_value": (
                        float(v.primary_metric_value)
                        if v.primary_metric_value is not None
                        else None
                    ),
                    "primary_status": v.primary_status,
                    "secondary_metric_name": v.secondary_metric_name,
                    "secondary_rate_pct": (
                        float(v.secondary_rate_pct) if v.secondary_rate_pct is not None else None
                    ),
                    "secondary_status": v.secondary_status,
                    "secondary_meets_limit": v.secondary_meets_limit,
                    "net_value_usd": (
                        float(v.net_value_usd) if v.net_value_usd is not None else None
                    ),
                    "net_value_per_dollar": (
                        float(v.net_value_per_dollar)
                        if v.net_value_per_dollar is not None
                        else None
                    ),
                }
            )
        return pd.DataFrame(rows)


def _rank_candidates(
    variants: list[VariantMetricSnapshot],
    *,
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"],
) -> list[VariantMetricSnapshot]:
    eligible = [
        v
        for v in variants
        if v.bookable
        and not v.metrics_blocked_by_pooling
        and v.primary_status == "confirmed"
        and v.primary_metric_value is not None
        and v.secondary_status == "confirmed"
        and v.secondary_meets_limit is True
    ]

    if objective == "cost_per_outcome":
        eligible.sort(
            key=lambda v: (
                v.primary_metric_value,  # type: ignore[arg-type]
                v.scope_id,
                v.ad_id,
            )
        )
    elif objective == "max_confirmed_outcomes":
        eligible.sort(
            key=lambda v: (
                -(v.total_qualifying_outcomes or 0),
                v.cost_per_outcome_usd if v.cost_per_outcome_usd is not None else Decimal("999999"),
                v.scope_id,
                v.ad_id,
            )
        )
    else:
        eligible.sort(
            key=lambda v: (
                -(v.net_value_per_dollar if v.net_value_per_dollar is not None else Decimal("-999999")),
                -(v.net_value_usd if v.net_value_usd is not None else Decimal("-999999")),
                v.scope_id,
                v.ad_id,
            )
        )
    return eligible


def _collect_exclusion_notes(
    variants: list[VariantMetricSnapshot],
    ab_results: list[ABStatisticalResult],
) -> list[str]:
    notes: list[str] = []
    for v in variants:
        if v.metrics_blocked_by_pooling:
            notes.append(
                f"({v.scope_id}, {v.ad_id}): metrics blocked ({v.pooling_reason or 'not_poolable'})."
            )
        if not v.bookable:
            notes.append(
                f"({v.scope_id}, {v.ad_id}): not bookable ({', '.join(v.non_bookable_reasons) or 'blocked'})."
            )
        elif v.secondary_meets_limit is False:
            notes.append(
                f"({v.scope_id}, {v.ad_id}): failed secondary limit ({v.secondary_rate_pct}%)."
            )
        elif v.secondary_status == "pending":
            notes.append(
                f"({v.scope_id}, {v.ad_id}): secondary metric pending at cutoff."
            )
        notes.extend(v.warnings)

    for ab in ab_results:
        if ab.temporal_blocked:
            notes.append(
                f"{ab.comparison_id}: A/B comparison excluded (reported_on={ab.reported_on} > as_of)."
            )
        if ab.pooling_blocked:
            notes.append(
                f"{ab.comparison_id}: A/B statistical inference blocked ({ab.pooling_reason or 'not_poolable'})."
            )
    return notes


def analyze_ad_and_scope_performance(
    pkg: CaseEvidencePackage,
    *,
    planned_rollout_spend_usd: Decimal | None = None,
    campaign_rules: list[CampaignRule] | None = None,
    alpha: float = 0.05,
) -> PerformanceSummary:
    """Compute unified metrics, SciPy/Statsmodels A/B tests, and financial evaluations for a case."""
    delivery_metrics = [
        compute_delivery_metrics(d, pkg.request, pkg.instructions) for d in pkg.deliveries
    ]

    by_sa: dict[tuple[str, str], list[DeliveryEvidenceRecord]] = defaultdict(list)
    for d in pkg.deliveries:
        by_sa[(d.scope_id, d.ad_id)].append(d)

    hints_by_sa: dict[tuple[str, str], VariantScopeSummary] = {
        (v.scope_id, v.ad_id): v for v in pkg.variant_scope_summaries
    }

    variant_metrics: list[VariantMetricSnapshot] = []
    for key in sorted(by_sa.keys()):
        hint = hints_by_sa.get(key)
        pool_status = hint.poolability_status if hint is not None else "single_delivery"
        pool_reason = hint.pooling_reason if hint is not None else None
        variant_metrics.append(
            compute_variant_scope_metrics(
                deliveries=by_sa[key],
                request=pkg.request,
                instructions=pkg.instructions,
                poolability_status=pool_status,
                pooling_reason=pool_reason,
                summary_hint=hint,
            )
        )

    ab_results = [
        analyze_ab_comparison_stats(comp, alpha=alpha, as_of=pkg.as_of)
        for comp in pkg.ab_comparisons
    ]

    fin_eval = evaluate_campaign_financials(
        pkg,
        planned_rollout_spend_usd=planned_rollout_spend_usd,
        campaign_rules=campaign_rules,
    )

    candidates = _rank_candidates(variant_metrics, objective=pkg.request.objective)
    notes = _collect_exclusion_notes(variant_metrics, ab_results)
    notes.extend(fin_eval.warnings)

    return PerformanceSummary(
        case_id=pkg.case_id,
        as_of=pkg.as_of,
        decision_deadline=pkg.request.decision_deadline,
        objective=pkg.request.objective,
        budget_usd=pkg.request.budget_usd,
        delivery_metrics=delivery_metrics,
        variant_metrics=variant_metrics,
        recommended_rollout_candidates=candidates,
        ab_statistical_results=ab_results,
        financial_evaluation=fin_eval,
        blocked_or_excluded_notes=notes,
    )
