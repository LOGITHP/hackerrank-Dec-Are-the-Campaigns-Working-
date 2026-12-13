"""Statistical A/B testing engine powered by SciPy and Statsmodels.

Enforces strict poolability gates (blocking confounded multi-delivery comparisons
such as ``ab-test_219``), distinguishes count-per-spend primary outcomes (Poisson /
conditional binomial rate-ratio tests) from binary secondary rate proportions
(Wilson CIs, two-proportion z-test, and Fisher's exact test for small samples).
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportions_ztest,
)
from statsmodels.stats.rates import (
    confint_poisson,
    confint_poisson_2indep,
    test_poisson_2indep,
)

from data_foundation.models import ABComparisonRecord, ABTestArmSummary


def _safe_float(val: float | np.floating | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


class ArmStatisticalSummary(BaseModel):
    """Per-arm exact rate and confidence interval summary."""

    model_config = ConfigDict(frozen=True)

    arm_id: str
    ad_ids: list[str]
    scope_ids: list[str]
    delivery_ids: list[str]
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"]
    pooling_reason: str | None = None
    total_spend_usd: Decimal | None = None
    qualifying_outcomes: int | None = None
    cost_per_outcome_usd: Decimal | None = None
    outcomes_per_dollar: float | None = None
    outcomes_per_dollar_ci_low: float | None = None
    outcomes_per_dollar_ci_high: float | None = None
    cpo_ci_low_usd: float | None = None
    cpo_ci_high_usd: float | None = None
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: Decimal | None = None
    secondary_wilson_ci_low_pct: float | None = None
    secondary_wilson_ci_high_pct: float | None = None
    secondary_meets_limit: bool | None = None


class PrimaryRateRatioTestResult(BaseModel):
    """Two-arm count-per-spend (Poisson / conditional binomial) rate-ratio comparison."""

    model_config = ConfigDict(frozen=True)

    arm_a_id: str
    arm_b_id: str
    arm_a_outcomes_per_dollar: float
    arm_b_outcomes_per_dollar: float
    rate_ratio_arm_b_over_a: float | None = None
    rate_ratio_ci_low: float | None = None
    rate_ratio_ci_high: float | None = None
    cpo_ratio_arm_b_over_a: float | None = None
    p_value_exact_cond: float
    p_value_poisson_means: float | None = None
    poisson_means_statistic: float | None = None
    statistically_significant: bool
    alpha: float


class SecondaryProportionTestResult(BaseModel):
    """Two-arm binary proportion comparison with automatic Fisher/z-test selection."""

    model_config = ConfigDict(frozen=True)

    arm_a_id: str
    arm_b_id: str
    arm_a_rate_pct: float
    arm_b_rate_pct: float
    rate_diff_b_minus_a_pct: float
    rate_diff_ci_low_pct: float | None = None
    rate_diff_ci_high_pct: float | None = None
    selected_test: Literal["fisher_exact", "proportions_ztest"]
    selection_reason: str
    min_expected_count: float
    p_value: float
    test_statistic: float | None = None
    fisher_odds_ratio: float | None = None
    fisher_p_value: float
    z_statistic: float | None = None
    z_p_value: float | None = None
    statistically_significant: bool
    alpha: float


class ABStatisticalResult(BaseModel):
    """Complete statistical evaluation for one ABComparisonRecord."""

    model_config = ConfigDict(frozen=True)

    comparison_id: str
    reported_on: str
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"]
    pooling_reason: str | None = None
    pooling_blocked: bool
    temporal_blocked: bool = False
    valid_for_inference: bool
    alpha: float = 0.05
    arms: list[ArmStatisticalSummary] = Field(default_factory=list)
    primary_rate_comparison: PrimaryRateRatioTestResult | None = None
    secondary_comparison: SecondaryProportionTestResult | None = None
    warnings: list[str] = Field(default_factory=list)


def _summarize_arm(arm: ABTestArmSummary, *, alpha: float, blocked: bool) -> ArmStatisticalSummary:
    if blocked or arm.poolability_status == "not_poolable":
        return ArmStatisticalSummary(
            arm_id=arm.arm_id,
            ad_ids=arm.ad_ids,
            scope_ids=arm.scope_ids,
            delivery_ids=arm.delivery_ids,
            poolability_status=arm.poolability_status,
            pooling_reason=arm.pooling_reason,
        )

    opd: float | None = None
    opd_lo: float | None = None
    opd_hi: float | None = None
    cpo_lo: float | None = None
    cpo_hi: float | None = None

    if (
        arm.outcome_status == "confirmed"
        and arm.qualifying_outcomes is not None
        and arm.total_spend_usd is not None
        and arm.total_spend_usd > Decimal("0")
    ):
        spend_f = float(arm.total_spend_usd)
        k = arm.qualifying_outcomes
        opd = k / spend_f
        lo, hi = confint_poisson(k, exposure=spend_f, alpha=alpha, method="exact-c")
        opd_lo = _safe_float(lo)
        opd_hi = _safe_float(hi)
        if opd_hi is not None and opd_hi > 0:
            cpo_lo = round(1.0 / opd_hi, 4)
        if opd_lo is not None and opd_lo > 0:
            cpo_hi = round(1.0 / opd_lo, 4)

    sec_lo: float | None = None
    sec_hi: float | None = None
    if (
        arm.secondary_status == "confirmed"
        and arm.secondary_numerator is not None
        and arm.secondary_denominator is not None
        and arm.secondary_denominator > 0
        and 0 <= arm.secondary_numerator <= arm.secondary_denominator
    ):
        w_lo, w_hi = proportion_confint(
            arm.secondary_numerator,
            arm.secondary_denominator,
            alpha=alpha,
            method="wilson",
        )
        sec_lo = round(float(w_lo) * 100.0, 4)
        sec_hi = round(float(w_hi) * 100.0, 4)

    return ArmStatisticalSummary(
        arm_id=arm.arm_id,
        ad_ids=arm.ad_ids,
        scope_ids=arm.scope_ids,
        delivery_ids=arm.delivery_ids,
        poolability_status=arm.poolability_status,
        pooling_reason=arm.pooling_reason,
        total_spend_usd=arm.total_spend_usd,
        qualifying_outcomes=arm.qualifying_outcomes,
        cost_per_outcome_usd=arm.cost_per_outcome_usd,
        outcomes_per_dollar=round(opd, 6) if opd is not None else None,
        outcomes_per_dollar_ci_low=round(opd_lo, 6) if opd_lo is not None else None,
        outcomes_per_dollar_ci_high=round(opd_hi, 6) if opd_hi is not None else None,
        cpo_ci_low_usd=cpo_lo,
        cpo_ci_high_usd=cpo_hi,
        secondary_numerator=arm.secondary_numerator,
        secondary_denominator=arm.secondary_denominator,
        secondary_rate_pct=arm.secondary_rate_pct,
        secondary_wilson_ci_low_pct=sec_lo,
        secondary_wilson_ci_high_pct=sec_hi,
        secondary_meets_limit=arm.secondary_meets_limit,
    )


def _compare_primary_rates(
    arm_a: ABTestArmSummary,
    arm_b: ABTestArmSummary,
    *,
    alpha: float,
) -> tuple[PrimaryRateRatioTestResult | None, list[str]]:
    warnings: list[str] = []
    if (
        arm_a.outcome_status != "confirmed"
        or arm_b.outcome_status != "confirmed"
        or arm_a.qualifying_outcomes is None
        or arm_b.qualifying_outcomes is None
        or arm_a.total_spend_usd is None
        or arm_b.total_spend_usd is None
        or arm_a.total_spend_usd <= Decimal("0")
        or arm_b.total_spend_usd <= Decimal("0")
    ):
        warnings.append("Primary rate-ratio comparison skipped: confirmed outcomes or positive spend missing.")
        return None, warnings

    k_a = arm_a.qualifying_outcomes
    k_b = arm_b.qualifying_outcomes
    s_a = float(arm_a.total_spend_usd)
    s_b = float(arm_b.total_spend_usd)
    rate_a = k_a / s_a
    rate_b = k_b / s_b

    if k_a == 0 and k_b == 0:
        warnings.append("Both arms recorded 0 qualifying outcomes; rate-ratio is undefined.")
        return (
            PrimaryRateRatioTestResult(
                arm_a_id=arm_a.arm_id,
                arm_b_id=arm_b.arm_id,
                arm_a_outcomes_per_dollar=0.0,
                arm_b_outcomes_per_dollar=0.0,
                rate_ratio_arm_b_over_a=None,
                p_value_exact_cond=1.0,
                statistically_significant=False,
                alpha=alpha,
            ),
            warnings,
        )

    if k_a > 0 and k_b > 0:
        cond_res = test_poisson_2indep(
            k_b,
            s_b,
            k_a,
            s_a,
            method="exact-cond",
            compare="ratio",
            alternative="two-sided",
        )
        p_exact = float(cond_res.pvalue)
        ratio = _safe_float(cond_res.ratio)
        cpo_ratio = (1.0 / ratio) if (ratio is not None and ratio > 0) else None
        ci_lo, ci_hi = confint_poisson_2indep(
            k_b,
            s_b,
            k_a,
            s_a,
            method="score",
            compare="ratio",
            alpha=alpha,
        )
        ci_lo_safe = _safe_float(ci_lo)
        ci_hi_safe = _safe_float(ci_hi)
    else:
        # Exact conditional two-sided binomial test without divide-by-zero in statsmodels
        total_k = k_a + k_b
        p_null = s_b / (s_a + s_b)
        b_test = stats.binomtest(k_b, total_k, p=p_null, alternative="two-sided")
        p_exact = float(b_test.pvalue)
        ratio = 0.0 if k_b == 0 else None
        cpo_ratio = None
        b_ci = stats.binomtest(k_b, total_k).proportion_ci(confidence_level=1.0 - alpha)
        scale = s_a / s_b
        ci_lo_safe = (b_ci.low / (1.0 - b_ci.low)) * scale if b_ci.low < 1.0 else None
        ci_hi_safe = (b_ci.high / (1.0 - b_ci.high)) * scale if b_ci.high < 1.0 else None
    pm_res = stats.poisson_means_test(k_b, s_b, k_a, s_a, alternative="two-sided")

    return (
        PrimaryRateRatioTestResult(
            arm_a_id=arm_a.arm_id,
            arm_b_id=arm_b.arm_id,
            arm_a_outcomes_per_dollar=round(rate_a, 6),
            arm_b_outcomes_per_dollar=round(rate_b, 6),
            rate_ratio_arm_b_over_a=round(ratio, 6) if ratio is not None else None,
            rate_ratio_ci_low=ci_lo_safe,
            rate_ratio_ci_high=ci_hi_safe,
            cpo_ratio_arm_b_over_a=round(cpo_ratio, 6) if cpo_ratio is not None else None,
            p_value_exact_cond=p_exact,
            p_value_poisson_means=_safe_float(pm_res.pvalue),
            poisson_means_statistic=_safe_float(pm_res.statistic),
            statistically_significant=(p_exact < alpha),
            alpha=alpha,
        ),
        warnings,
    )


def _compare_secondary_proportions(
    arm_a: ABTestArmSummary,
    arm_b: ABTestArmSummary,
    *,
    alpha: float,
) -> tuple[SecondaryProportionTestResult | None, list[str]]:
    warnings: list[str] = []
    if (
        arm_a.secondary_status != "confirmed"
        or arm_b.secondary_status != "confirmed"
        or arm_a.secondary_numerator is None
        or arm_a.secondary_denominator is None
        or arm_b.secondary_numerator is None
        or arm_b.secondary_denominator is None
        or arm_a.secondary_denominator <= 0
        or arm_b.secondary_denominator <= 0
    ):
        warnings.append("Secondary proportion test skipped: one or both arms lack confirmed counts.")
        return None, warnings

    num_a, den_a = arm_a.secondary_numerator, arm_a.secondary_denominator
    num_b, den_b = arm_b.secondary_numerator, arm_b.secondary_denominator
    fail_a = den_a - num_a
    fail_b = den_b - num_b
    if fail_a < 0 or fail_b < 0 or num_a < 0 or num_b < 0:
        warnings.append("Invalid secondary counts (numerator > denominator or negative).")
        return None, warnings

    table = np.array([[num_a, fail_a], [num_b, fail_b]], dtype=float)
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    total = float(table.sum())
    expected = (row_sums @ col_sums) / total if total > 0 else np.zeros_like(table)
    min_expected = float(expected.min())

    fisher_or_raw, fisher_p_raw = stats.fisher_exact(table, alternative="two-sided")
    fisher_or = _safe_float(fisher_or_raw)
    fisher_p = float(fisher_p_raw)

    z_stat: float | None = None
    z_p: float | None = None
    if (num_a + num_b) > 0 and (fail_a + fail_b) > 0:
        z_raw, zp_raw = proportions_ztest([num_a, num_b], [den_a, den_b])
        z_stat = _safe_float(z_raw)
        z_p = _safe_float(zp_raw)

    small_sample = min_expected < 5.0 or min(den_a, den_b) < 30 or z_p is None
    if small_sample:
        selected_test: Literal["fisher_exact", "proportions_ztest"] = "fisher_exact"
        selected_p = fisher_p
        selected_stat = fisher_or
        reason = (
            f"Fisher's exact test selected (min_expected={min_expected:.2f} < 5 or "
            f"min_n={min(den_a, den_b)} < 30)."
        )
    else:
        selected_test = "proportions_ztest"
        selected_p = float(z_p)  # type: ignore[arg-type]
        selected_stat = z_stat
        reason = (
            f"Two-proportion z-test selected (min_expected={min_expected:.2f} >= 5 and "
            f"min_n={min(den_a, den_b)} >= 30)."
        )

    rate_a_pct = (num_a / den_a) * 100.0
    rate_b_pct = (num_b / den_b) * 100.0
    diff_lo, diff_hi = confint_proportions_2indep(
        num_b,
        den_b,
        num_a,
        den_a,
        method="newcomb",
        alpha=alpha,
    )

    return (
        SecondaryProportionTestResult(
            arm_a_id=arm_a.arm_id,
            arm_b_id=arm_b.arm_id,
            arm_a_rate_pct=round(rate_a_pct, 4),
            arm_b_rate_pct=round(rate_b_pct, 4),
            rate_diff_b_minus_a_pct=round(rate_b_pct - rate_a_pct, 4),
            rate_diff_ci_low_pct=round(float(diff_lo) * 100.0, 4),
            rate_diff_ci_high_pct=round(float(diff_hi) * 100.0, 4),
            selected_test=selected_test,
            selection_reason=reason,
            min_expected_count=round(min_expected, 4),
            p_value=selected_p,
            test_statistic=selected_stat,
            fisher_odds_ratio=fisher_or,
            fisher_p_value=fisher_p,
            z_statistic=z_stat,
            z_p_value=z_p,
            statistically_significant=(selected_p < alpha),
            alpha=alpha,
        ),
        warnings,
    )


def analyze_ab_comparison_stats(
    comparison: ABComparisonRecord,
    *,
    alpha: float = 0.05,
    as_of: str | None = None,
) -> ABStatisticalResult:
    """Run assumption-checked SciPy/Statsmodels A/B statistics on an ABComparisonRecord.

    Strictly refuses pooling and statistical inference when ``poolability_status == 'not_poolable'``
    on either the comparison or any constituent arm, or when ``reported_on > as_of``.
    """
    warnings: list[str] = []

    if as_of is not None and comparison.reported_on > as_of:
        warnings.append(
            f"{comparison.comparison_id} excluded: reported_on={comparison.reported_on} > as_of={as_of}."
        )
        arm_summaries = [_summarize_arm(arm, alpha=alpha, blocked=True) for arm in comparison.arms]
        return ABStatisticalResult(
            comparison_id=comparison.comparison_id,
            reported_on=comparison.reported_on,
            poolability_status=comparison.poolability_status,
            pooling_reason=comparison.pooling_reason,
            pooling_blocked=False,
            temporal_blocked=True,
            valid_for_inference=False,
            alpha=alpha,
            arms=arm_summaries,
            warnings=warnings,
        )

    any_arm_non_poolable = any(a.poolability_status == "not_poolable" for a in comparison.arms)
    pooling_blocked = comparison.poolability_status == "not_poolable" or any_arm_non_poolable

    if pooling_blocked:
        reason = comparison.pooling_reason or "Non-poolable or confounded delivery block detected."
        warnings.append(
            f"{comparison.comparison_id} has poolability_status='not_poolable' ({reason}). "
            "Pooling and statistical inference are blocked."
        )
        arm_summaries = [_summarize_arm(arm, alpha=alpha, blocked=True) for arm in comparison.arms]
        return ABStatisticalResult(
            comparison_id=comparison.comparison_id,
            reported_on=comparison.reported_on,
            poolability_status="not_poolable",
            pooling_reason=reason,
            pooling_blocked=True,
            valid_for_inference=False,
            alpha=alpha,
            arms=arm_summaries,
            warnings=warnings,
        )

    arm_summaries = [_summarize_arm(arm, alpha=alpha, blocked=False) for arm in comparison.arms]

    if len(comparison.arms) < 2:
        warnings.append(
            f"{comparison.comparison_id} has fewer than 2 arms ({len(comparison.arms)}); "
            "two-arm comparison skipped."
        )
        return ABStatisticalResult(
            comparison_id=comparison.comparison_id,
            reported_on=comparison.reported_on,
            poolability_status=comparison.poolability_status,
            pooling_reason=comparison.pooling_reason,
            pooling_blocked=False,
            valid_for_inference=False,
            alpha=alpha,
            arms=arm_summaries,
            warnings=warnings,
        )

    arm_a, arm_b = comparison.arms[0], comparison.arms[1]
    if len(comparison.arms) > 2:
        warnings.append(
            f"{comparison.comparison_id} has {len(comparison.arms)} arms; "
            f"pairwise test evaluates {arm_a.arm_id} vs {arm_b.arm_id}."
        )

    prim_res, prim_warns = _compare_primary_rates(arm_a, arm_b, alpha=alpha)
    sec_res, sec_warns = _compare_secondary_proportions(arm_a, arm_b, alpha=alpha)
    warnings.extend(prim_warns)
    warnings.extend(sec_warns)

    valid = (prim_res is not None) or (sec_res is not None)
    return ABStatisticalResult(
        comparison_id=comparison.comparison_id,
        reported_on=comparison.reported_on,
        poolability_status=comparison.poolability_status,
        pooling_reason=comparison.pooling_reason,
        pooling_blocked=False,
        valid_for_inference=valid,
        alpha=alpha,
        arms=arm_summaries,
        primary_rate_comparison=prim_res,
        secondary_comparison=sec_res,
        warnings=warnings,
    )
