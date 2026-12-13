"""TDD tests for Task 4: metric calculator, SciPy/Statsmodels A/B engine, financial calculator, and analyzer."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import warnings

import pytest

from data_foundation.graph import run_data_foundation_graph
from data_foundation.models import (
    ABComparisonRecord,
    ABTestArmSummary,
    SharedAdCapSpec,
    TestSlotSpec as SlotSpec,
)
from src.analytics import (
    ABStatisticalResult,
    FinancialEvaluationResult,
    PerformanceSummary,
    analyze_ab_comparison_stats,
    analyze_ad_and_scope_performance,
    compute_cost_per_outcome,
    compute_delivery_metrics,
    compute_max_secondary_failures_tolerated,
    compute_net_value,
    compute_net_value_per_dollar,
    compute_variant_scope_metrics,
    evaluate_campaign_financials,
    resolve_effective_unit_value_usd,
)
from src.data.canonical_models import CampaignRule


def test_decimal_metrics_case_01_03_12_27(tmp_path: Path) -> None:
    """Verify exact Decimal CPO, outcomes, secondary limits, tolerability, and net value."""
    # Pure function sanity checks
    assert compute_cost_per_outcome(Decimal("72.00"), 8) == Decimal("9.00")
    assert compute_cost_per_outcome(Decimal("72.00"), 0) is None
    assert compute_net_value(15, Decimal("26.00"), Decimal("61.00")) == Decimal("329.00")
    assert compute_net_value_per_dollar(Decimal("329.00"), Decimal("61.00")) == Decimal("5.39")
    assert compute_max_secondary_failures_tolerated(24, "<=", Decimal("6.0")) == 1

    # case_01: Starbucks Boston/Seattle CPO & secondary limit
    pkg01 = run_data_foundation_graph("case_01", cache_dir=tmp_path)
    summary01 = analyze_ad_and_scope_performance(pkg01)
    by_sa01 = {(v.scope_id, v.ad_id): v for v in summary01.variant_metrics}

    assert by_sa01[("scope_110", "ad_12")].cost_per_outcome_usd == Decimal("9.00")
    assert by_sa01[("scope_110", "ad_12")].secondary_rate_pct == Decimal("4.00")
    assert by_sa01[("scope_110", "ad_12")].secondary_meets_limit is True

    assert by_sa01[("scope_110", "ad_13")].cost_per_outcome_usd == Decimal("6.00")
    assert by_sa01[("scope_110", "ad_13")].secondary_rate_pct == Decimal("12.00")
    assert by_sa01[("scope_110", "ad_13")].secondary_meets_limit is False

    assert by_sa01[("scope_29", "ad_12")].cost_per_outcome_usd == Decimal("10.00")
    assert by_sa01[("scope_29", "ad_12")].secondary_status == "pending"
    assert by_sa01[("scope_29", "ad_12")].secondary_meets_limit is None

    # case_03: Target Chicago max_confirmed_outcomes + tolerated late orders
    pkg03 = run_data_foundation_graph("case_03", cache_dir=tmp_path)
    summary03 = analyze_ad_and_scope_performance(pkg03)
    by_sa03 = {(v.scope_id, v.ad_id): v for v in summary03.variant_metrics}
    s76_a06 = by_sa03[("scope_76", "ad_06")]
    assert s76_a06.total_qualifying_outcomes == 15
    assert s76_a06.secondary_rate_pct == Decimal("4.17")
    assert s76_a06.secondary_meets_limit is True
    assert s76_a06.max_secondary_failures_tolerated == 1

    # case_12: Barnes & Noble net_value & net contribution per dollar of spend
    pkg12 = run_data_foundation_graph("case_12", cache_dir=tmp_path)
    summary12 = analyze_ad_and_scope_performance(pkg12)
    by_sa12 = {(v.scope_id, v.ad_id): v for v in summary12.variant_metrics}
    assert by_sa12[("scope_101", "ad_53")].net_value_usd == Decimal("329.00")
    assert by_sa12[("scope_101", "ad_53")].net_value_per_dollar == Decimal("5.39")
    assert by_sa12[("scope_46", "ad_53")].net_value_usd == Decimal("343.00")
    assert by_sa12[("scope_46", "ad_53")].net_value_per_dollar == Decimal("4.70")

    # case_27: Bose net_value and marginal impact per reversed order ($42)
    pkg27 = run_data_foundation_graph("case_27", cache_dir=tmp_path)
    summary27 = analyze_ad_and_scope_performance(pkg27)
    by_sa27 = {(v.scope_id, v.ad_id): v for v in summary27.variant_metrics}
    assert by_sa27[("scope_26", "ad_124")].net_value_usd == Decimal("620.00")
    assert by_sa27[("scope_07", "ad_123")].net_value_usd == Decimal("536.00")
    assert by_sa27[("scope_26", "ad_124")].marginal_outcome_value_usd == Decimal("42.00")

    # Non-poolable deliveries must never be aggregated
    blocked = compute_variant_scope_metrics(
        deliveries=[d for d in pkg01.deliveries if d.scope_id == "scope_110" and d.ad_id == "ad_12"],
        request=pkg01.request,
        instructions=pkg01.instructions,
        poolability_status="not_poolable",
    )
    assert blocked.metrics_blocked_by_pooling is True
    assert blocked.total_spend_usd is None
    assert blocked.cost_per_outcome_usd is None


def test_ab_statistics_pooling_and_small_sample_fisher(tmp_path: Path) -> None:
    """Verify Wilson CIs, Fisher exact for small samples, z-test + Poisson rate ratio for pooled tests, and blocking of ab-test_219."""
    # Small-sample test: ab-test_01 (3/25 vs 1/25, n=25 < 30, expected cell < 5 -> Fisher exact)
    pkg01 = run_data_foundation_graph("case_01", cache_dir=tmp_path)
    res01: ABStatisticalResult = analyze_ab_comparison_stats(pkg01.ab_comparisons[0])
    assert res01.comparison_id == "ab-test_01"
    assert res01.valid_for_inference is True
    assert res01.pooling_blocked is False
    assert res01.secondary_comparison is not None
    assert res01.secondary_comparison.selected_test == "fisher_exact"
    assert res01.secondary_comparison.min_expected_count < 5.0
    assert res01.secondary_comparison.p_value == pytest.approx(0.609205, abs=1e-4)

    arm1 = res01.arms[0]
    assert arm1.secondary_wilson_ci_low_pct is not None
    assert arm1.secondary_wilson_ci_high_pct is not None
    assert arm1.secondary_wilson_ci_low_pct < float(arm1.secondary_rate_pct or 0) < arm1.secondary_wilson_ci_high_pct
    assert res01.primary_rate_comparison is not None
    assert res01.primary_rate_comparison.rate_ratio_arm_b_over_a == pytest.approx(8.0 / 12.0, abs=1e-4)

    # Pooled valid block: ab-test_412 (104/$880.16 vs 192/$880.16; secondary 88/1008 vs 64/720)
    pkg412 = run_data_foundation_graph("case_412", cache_dir=tmp_path)
    res412 = analyze_ab_comparison_stats(pkg412.ab_comparisons[0])
    assert res412.comparison_id == "ab-test_412"
    assert res412.poolability_status == "poolable"
    assert res412.valid_for_inference is True
    assert res412.pooling_blocked is False
    assert res412.secondary_comparison is not None
    assert res412.secondary_comparison.selected_test == "proportions_ztest"
    assert res412.secondary_comparison.p_value == pytest.approx(0.90856, abs=1e-4)
    assert res412.primary_rate_comparison is not None
    assert res412.primary_rate_comparison.rate_ratio_arm_b_over_a == pytest.approx(192.0 / 104.0, abs=1e-4)
    assert res412.primary_rate_comparison.p_value_exact_cond < 1e-5

    # Confounded non-poolable block: ab-test_219 must be strictly blocked
    pkg219 = run_data_foundation_graph("case_219", cache_dir=tmp_path)
    res219 = analyze_ab_comparison_stats(pkg219.ab_comparisons[0])
    assert res219.comparison_id == "ab-test_219"
    assert res219.poolability_status == "not_poolable"
    assert res219.valid_for_inference is False
    assert res219.pooling_blocked is True
    assert res219.primary_rate_comparison is None
    assert res219.secondary_comparison is None
    assert any("not_poolable" in w.lower() or "pool" in w.lower() for w in res219.warnings)

    # Guard against manual not_poolable status even if arms carry numbers
    synthetic_bad = ABComparisonRecord(
        comparison_id="ab-test_synthetic",
        reported_on="2026-06-05",
        poolability_status="not_poolable",
        pooling_reason="Confounded refill delivery",
        arms=[
            ABTestArmSummary(
                arm_id="arm_01",
                delivery_ids=["d1"],
                ad_ids=["ad_1"],
                scope_ids=["s1"],
                poolability_status="single_delivery",
                raw_assignment_method="rand",
                norm_assignment_method="rand",
                raw_changed_element="a",
                norm_changed_element="a",
                raw_held_fixed="b",
                norm_held_fixed="b",
                total_spend_usd=Decimal("100"),
                qualifying_outcomes=20,
                outcome_status="confirmed",
                cost_per_outcome_usd=Decimal("5.00"),
                secondary_numerator=2,
                secondary_denominator=40,
                secondary_rate_pct=Decimal("5.00"),
                secondary_status="confirmed",
                secondary_meets_limit=True,
            ),
            ABTestArmSummary(
                arm_id="arm_02",
                delivery_ids=["d2", "d3"],
                ad_ids=["ad_2"],
                scope_ids=["s1"],
                poolability_status="not_poolable",
                raw_assignment_method="refill",
                norm_assignment_method="refill",
                raw_changed_element="a",
                norm_changed_element="a",
                raw_held_fixed="b",
                norm_held_fixed="b",
                total_spend_usd=Decimal("100"),
                qualifying_outcomes=40,
                outcome_status="confirmed",
                cost_per_outcome_usd=Decimal("2.50"),
                secondary_numerator=2,
                secondary_denominator=40,
                secondary_rate_pct=Decimal("5.00"),
                secondary_status="confirmed",
                secondary_meets_limit=True,
            ),
        ],
    )
    res_syn = analyze_ab_comparison_stats(synthetic_bad)
    assert res_syn.valid_for_inference is False
    assert res_syn.pooling_blocked is True


def test_financial_calculator_reservation_unit_values_and_test_schedules(tmp_path: Path) -> None:
    """Verify case_59 floor reservation, case_36 per-ad value, case_63 indivisible blocks, case_82 shared cap, and case_50/case_433 test schedules."""
    # case_59: CHAGEE floor reservation net value after $0.55 incentive_cost_usd
    pkg59 = run_data_foundation_graph("case_59", cache_dir=tmp_path)
    fin59: FinancialEvaluationResult = evaluate_campaign_financials(pkg59)
    assert fin59.is_reservation_alternative_mode is True
    res_by_ad = {v.ad_id: v for v in fin59.variant_evaluations if v.scope_id == "scope_340"}
    assert res_by_ad["ad_101"].unit_value_used_usd == Decimal("9.20")
    assert res_by_ad["ad_101"].incentive_cost_used_usd == Decimal("0.55")
    assert res_by_ad["ad_101"].net_unit_value_usd == Decimal("8.65")
    assert res_by_ad["ad_101"].projected_outcomes == 21
    assert res_by_ad["ad_101"].projected_net_value_usd == Decimal("46.65")

    assert res_by_ad["ad_102"].unit_value_used_usd == Decimal("6.30")
    assert res_by_ad["ad_102"].projected_outcomes == 28
    assert res_by_ad["ad_102"].projected_net_value_usd == Decimal("26.00")
    assert fin59.recommended_mutually_exclusive_winner is not None
    assert fin59.recommended_mutually_exclusive_winner.ad_id == "ad_101"

    # Negative projected net value in reservation mode must recommend no allocation
    pkg59_neg = pkg59.model_copy(
        update={
            "request": pkg59.request.model_copy(update={"incentive_cost_usd": Decimal("8.50")}),
        }
    )
    fin59_neg = evaluate_campaign_financials(pkg59_neg)
    assert fin59_neg.recommended_mutually_exclusive_winner is None
    assert all(
        (v.projected_net_value_usd or Decimal("0")) <= Decimal("0")
        for v in fin59_neg.variant_evaluations
        if v.scope_id == "scope_340"
    )

    # case_36: per_ad_unit_value_usd ($22 ad_09 vs $25 ad_11)
    pkg36 = run_data_foundation_graph("case_36", cache_dir=tmp_path)
    fin36 = evaluate_campaign_financials(pkg36)
    v36 = {v.ad_id: v for v in fin36.variant_evaluations}
    assert v36["ad_09"].unit_value_used_usd == Decimal("22")
    assert v36["ad_09"].observed_net_value_usd == Decimal("4819.36")
    assert v36["ad_11"].unit_value_used_usd == Decimal("25")
    assert v36["ad_11"].observed_net_value_usd == Decimal("4259.36")
    assert v36["ad_09"].observed_net_value_usd > v36["ad_11"].observed_net_value_usd

    # case_63: indivisible block price projection with floor rounding
    pkg63 = run_data_foundation_graph("case_63", cache_dir=tmp_path)
    fin63 = evaluate_campaign_financials(pkg63)
    v63 = {v.ad_id: v for v in fin63.variant_evaluations if v.scope_id == "scope_345"}
    assert v63["ad_28"].is_indivisible_block is True
    assert v63["ad_28"].indivisible_block_price_usd == Decimal("131")
    assert v63["ad_28"].projected_outcomes == 27
    assert v63["ad_29"].indivisible_block_price_usd == Decimal("62")
    assert v63["ad_29"].projected_outcomes == 9
    assert fin63.recommended_mutually_exclusive_winner is not None
    assert fin63.recommended_mutually_exclusive_winner.ad_id == "ad_28"

    # case_82: shared ad cap ($110 effective 2026-10-05 vs $125 budget)
    pkg82 = run_data_foundation_graph("case_82", cache_dir=tmp_path)
    fin82 = evaluate_campaign_financials(pkg82)
    assert fin82.shared_cap_evaluation is not None
    assert fin82.shared_cap_evaluation.effective_cap_usd == Decimal("110")
    assert fin82.shared_cap_evaluation.ad_ids == ["ad_135", "ad_136"]
    assert fin82.shared_cap_evaluation.effective_on_valid is True

    # case_50: test cost = 2*22 + 6 = 50 <= remaining 51 (166 - 47 - 68), schedule fits Jan 31
    pkg50 = run_data_foundation_graph("case_50", cache_dir=tmp_path)
    fin50 = evaluate_campaign_financials(pkg50, planned_rollout_spend_usd=Decimal("115"))
    assert fin50.available_for_test_usd == Decimal("51")
    assert len(fin50.test_slot_evaluations) == 1
    slot50 = fin50.test_slot_evaluations[0]
    assert slot50.total_test_cost_usd == Decimal("50")
    assert slot50.fits_budget is True
    assert slot50.delivery_days_needed == 1
    assert slot50.total_days_needed == 3
    assert slot50.expected_result_date == "2026-01-31"
    assert slot50.fits_deadline is True
    assert slot50.feasible is True

    # case_433: Standard ($28, 2026-02-26) misses deadline; Accelerated ($22, 2026-02-25) fits
    pkg433 = run_data_foundation_graph("case_433", cache_dir=tmp_path)
    fin433 = evaluate_campaign_financials(pkg433, planned_rollout_spend_usd=Decimal("110"))
    assert fin433.available_for_test_usd == Decimal("30")
    slots433 = {s.slot_name: s for s in fin433.test_slot_evaluations}
    assert slots433["Standard"].fits_budget is True
    assert slots433["Standard"].fits_deadline is False
    assert slots433["Standard"].feasible is False
    assert slots433["Accelerated"].fits_budget is True
    assert slots433["Accelerated"].meets_recipient_capacity is True
    assert slots433["Accelerated"].fits_deadline is True
    assert slots433["Accelerated"].feasible is True
    assert fin433.recommended_test_slot is not None
    assert fin433.recommended_test_slot.slot_name == "Accelerated"


def test_performance_analyzer_end_to_end_and_dataframe(tmp_path: Path) -> None:
    """Verify PerformanceSummary combines metrics, A/B stats, financials, and DataFrame export."""
    pkg412 = run_data_foundation_graph("case_412", cache_dir=tmp_path)
    summary: PerformanceSummary = analyze_ad_and_scope_performance(pkg412)
    assert summary.case_id == "case_412"
    assert len(summary.ab_statistical_results) == 1
    assert summary.ab_statistical_results[0].poolability_status == "poolable"
    assert summary.recommended_rollout_candidates[0].ad_id == "ad_146"
    df = summary.to_pandas_dataframe()
    assert not df.empty
    assert {"scope_id", "ad_id", "bookable", "primary_metric_value", "secondary_rate_pct"}.issubset(
        set(df.columns)
    )


def test_edge_cases_zero_counts_fixed_bundles_and_future_terms(tmp_path: Path) -> None:
    """Verify zero-outcome Poisson CI handling, fixed bundle evaluation (case_442), and future-dated term blocking."""
    zero_comp = ABComparisonRecord(
        comparison_id="ab-test_zero",
        reported_on="2026-06-05",
        poolability_status="single_delivery",
        arms=[
            ABTestArmSummary(
                arm_id="arm_01",
                delivery_ids=["d1"],
                ad_ids=["ad_1"],
                scope_ids=["s1"],
                poolability_status="single_delivery",
                raw_assignment_method="rand",
                norm_assignment_method="rand",
                raw_changed_element="a",
                norm_changed_element="a",
                raw_held_fixed="b",
                norm_held_fixed="b",
                total_spend_usd=Decimal("100"),
                qualifying_outcomes=0,
                outcome_status="confirmed",
                cost_per_outcome_usd=None,
                secondary_numerator=0,
                secondary_denominator=20,
                secondary_rate_pct=Decimal("0.00"),
                secondary_status="confirmed",
                secondary_meets_limit=True,
            ),
            ABTestArmSummary(
                arm_id="arm_02",
                delivery_ids=["d2"],
                ad_ids=["ad_2"],
                scope_ids=["s1"],
                poolability_status="single_delivery",
                raw_assignment_method="rand",
                norm_assignment_method="rand",
                raw_changed_element="a",
                norm_changed_element="a",
                raw_held_fixed="b",
                norm_held_fixed="b",
                total_spend_usd=Decimal("100"),
                qualifying_outcomes=5,
                outcome_status="confirmed",
                cost_per_outcome_usd=Decimal("20.00"),
                secondary_numerator=0,
                secondary_denominator=20,
                secondary_rate_pct=Decimal("0.00"),
                secondary_status="confirmed",
                secondary_meets_limit=True,
            ),
        ],
    )
    res_zero = analyze_ab_comparison_stats(zero_comp)
    assert res_zero.valid_for_inference is True
    assert res_zero.primary_rate_comparison is not None
    assert res_zero.primary_rate_comparison.rate_ratio_ci_low == pytest.approx(0.916356, abs=1e-4)
    assert res_zero.primary_rate_comparison.rate_ratio_ci_high is None
    assert res_zero.secondary_comparison is not None
    assert res_zero.secondary_comparison.selected_test == "fisher_exact"
    assert res_zero.secondary_comparison.p_value == pytest.approx(1.0)

    # case_442 fixed booking bundles
    pkg442 = run_data_foundation_graph("case_442", cache_dir=tmp_path)
    fin442 = evaluate_campaign_financials(pkg442)
    assert len(fin442.fixed_option_evaluations) == 3
    assert any(opt.feasible for opt in fin442.fixed_option_evaluations)

    # Future-dated per_ad_unit_value_usd must be blocked
    pkg36 = run_data_foundation_graph("case_36", cache_dir=tmp_path)
    pkg36_future = pkg36.model_copy(
        update={
            "instructions": pkg36.instructions.model_copy(
                update={"signed_terms_effective_on": "2099-01-01"}
            )
        }
    )
    fin36_future = evaluate_campaign_financials(pkg36_future)
    assert all(v.unit_value_used_usd is None for v in fin36_future.variant_evaluations)
    assert any("2099-01-01" in w for w in fin36_future.warnings)

    # Insufficient budget for indivisible block
    pkg63 = run_data_foundation_graph("case_63", cache_dir=tmp_path)
    pkg63_low = pkg63.model_copy(
        update={"request": pkg63.request.model_copy(update={"budget_usd": Decimal("50")})}
    )
    fin63_low = evaluate_campaign_financials(pkg63_low)
    assert fin63_low.recommended_mutually_exclusive_winner is None


def test_review_fix_round_1_regressions(tmp_path: Path) -> None:
    """Regression suite for all 5 Important review fixes and minor cleanups."""
    # 1. Future-dated signed_contribution_per_order_usd & ActiveAdLimitRecord cutoff guards
    pkg59 = run_data_foundation_graph("case_59", cache_dir=tmp_path)
    pkg59_future_terms = pkg59.model_copy(
        update={
            "instructions": pkg59.instructions.model_copy(
                update={"signed_terms_effective_on": "2099-01-01"}
            )
        }
    )
    val_101, warn_101 = resolve_effective_unit_value_usd(
        ad_id="ad_101",
        request=pkg59_future_terms.request,
        instructions=pkg59_future_terms.instructions,
    )
    assert val_101 is None
    assert warn_101 is not None and "2099-01-01" in warn_101

    # Also test ActiveAdLimitRecord effective_on > as_of blocks signed contribution & propagates to delivery warnings
    d_101 = next(d for d in pkg59.deliveries if d.ad_id == "ad_101" and d.scope_id == "scope_340")
    assert d_101.active_ad_limit is not None
    d_101_future = d_101.model_copy(
        update={
            "active_ad_limit": d_101.active_ad_limit.model_copy(
                update={"effective_on": "2099-02-01", "is_effective_at_cutoff": False}
            )
        }
    )
    deliv_snap = compute_delivery_metrics(d_101_future, pkg59.request, pkg59.instructions)
    assert deliv_snap.unit_value_used_usd is None
    assert any("2099-02-01" in w for w in deliv_snap.warnings)

    # 2. campaign_rules reconciliation (applies active rule, excludes future rule)
    pkg36 = run_data_foundation_graph("case_36", cache_dir=tmp_path)
    active_rule = CampaignRule(
        rule_id="rule_override_ad11",
        source_id="src_1",
        rule_type="financial_formula",
        description="Override ad_11 unit value",
        effective_on=pkg36.as_of,
        reported_on=pkg36.as_of,
        parameters={"ad_id": "ad_11", "per_ad_unit_value_usd": "35.00"},
    )
    future_rule = CampaignRule(
        rule_id="rule_future_ad09",
        source_id="src_2",
        rule_type="financial_formula",
        description="Future override",
        effective_on="2099-01-01",
        reported_on=pkg36.as_of,
        parameters={"ad_id": "ad_09", "per_ad_unit_value_usd": "99.00"},
    )
    fin_rules = evaluate_campaign_financials(pkg36, campaign_rules=[active_rule, future_rule])
    assert "rule_override_ad11" in fin_rules.applied_rule_ids
    assert "rule_future_ad09" not in fin_rules.applied_rule_ids
    by_ad_rules = {v.ad_id: v for v in fin_rules.variant_evaluations}
    assert by_ad_rules["ad_11"].unit_value_used_usd == Decimal("35.00")
    assert by_ad_rules["ad_09"].unit_value_used_usd == Decimal("22")
    assert any("rule_future_ad09" in w for w in fin_rules.warnings)

    # 3. not_poolable variant must be blocked in financial_calculator and winner selection
    pkg59_np = pkg59.model_copy(
        update={
            "variant_scope_summaries": [
                v.model_copy(
                    update={"poolability_status": "not_poolable", "pooling_reason": "Confounded refill"}
                )
                if (v.scope_id == "scope_340" and v.ad_id == "ad_101")
                else v
                for v in pkg59.variant_scope_summaries
            ]
        }
    )
    fin59_np = evaluate_campaign_financials(pkg59_np)
    eval_101 = next(
        e for e in fin59_np.variant_evaluations if e.scope_id == "scope_340" and e.ad_id == "ad_101"
    )
    assert eval_101.blocked_by_pooling is True
    assert eval_101.projected_outcomes is None
    assert eval_101.projected_net_value_usd is None
    assert fin59_np.recommended_mutually_exclusive_winner is not None
    assert fin59_np.recommended_mutually_exclusive_winner.ad_id == "ad_102"

    # 4. Strict TestSlotEvaluation.feasible when optional constraint fields are missing (None)
    pkg50 = run_data_foundation_graph("case_50", cache_dir=tmp_path)
    incomplete_slot = SlotSpec(
        slot_name="Incomplete Slot",
        source_limit_id="ad-limit_x",
        ad_id="ad_01",
        scope_id="scope_287",
        total_test_cost_usd=Decimal("20"),
        min_recipients_per_arm=16,
        available_recipients_per_arm=None,  # Unknown capacity -> meets_recipient_capacity is None
    )
    pkg50_inc = pkg50.model_copy(
        update={
            "request": pkg50.request.model_copy(
                update={"norm_question": "price the test and report by Jan 31"}
            ),
            "instructions": pkg50.instructions.model_copy(update={"test_slot_specs": [incomplete_slot]}),
        }
    )
    fin50_inc = evaluate_campaign_financials(pkg50_inc, planned_rollout_spend_usd=Decimal("100"))
    assert fin50_inc.test_slot_evaluations[0].meets_recipient_capacity is None
    assert fin50_inc.test_slot_evaluations[0].feasible is False

    # Abbreviated month ('Jan 31') also resolves test deadline cleanly
    pkg50_abbrev = pkg50.model_copy(
        update={
            "request": pkg50.request.model_copy(
                update={"norm_question": "decide whether both arms can report by Jan 31."}
            )
        }
    )
    fin50_abbrev = evaluate_campaign_financials(pkg50_abbrev, planned_rollout_spend_usd=Decimal("115"))
    assert fin50_abbrev.test_slot_evaluations[0].result_deadline == "2026-01-31"
    assert fin50_abbrev.test_slot_evaluations[0].fits_deadline is True

    # Invalid dated_caps date rejected cleanly
    pkg82 = run_data_foundation_graph("case_82", cache_dir=tmp_path)
    pkg82_bad_date = pkg82.model_copy(
        update={
            "instructions": pkg82.instructions.model_copy(
                update={
                    "shared_ad_cap": SharedAdCapSpec(
                        ad_ids=["ad_135", "ad_136"],
                        effective_cap_usd=Decimal("110"),
                        effective_on=None,
                        dated_caps=[{"effective_on": "", "cap_usd": "110"}],
                    )
                }
            )
        }
    )
    fin82_bad = evaluate_campaign_financials(pkg82_bad_date)
    assert fin82_bad.shared_cap_evaluation is not None
    assert fin82_bad.shared_cap_evaluation.effective_on_valid is False
    assert fin82_bad.shared_cap_evaluation.effective_cap_usd is None

    # 5. Defensive reported_on <= as_of guard on ab_comparisons + zero RuntimeWarning check
    pkg01 = run_data_foundation_graph("case_01", cache_dir=tmp_path)
    future_ab = pkg01.ab_comparisons[0].model_copy(update={"reported_on": "2099-12-31"})
    ab_res_future = analyze_ab_comparison_stats(future_ab, as_of=pkg01.as_of)
    assert ab_res_future.temporal_blocked is True
    assert ab_res_future.valid_for_inference is False
    assert ab_res_future.primary_rate_comparison is None
    assert ab_res_future.secondary_comparison is None

    pkg01_future_ab = pkg01.model_copy(update={"ab_comparisons": [future_ab]})
    summary01_future = analyze_ad_and_scope_performance(pkg01_future_ab)
    assert summary01_future.ab_statistical_results[0].temporal_blocked is True
    assert any("reported_on=2099-12-31" in n for n in summary01_future.blocked_or_excluded_notes)

    # Confirm 0-count primary rate-ratio comparison emits zero RuntimeWarnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        analyze_ab_comparison_stats(
            ABComparisonRecord(
                comparison_id="ab-test_warncheck",
                reported_on="2026-06-05",
                poolability_status="single_delivery",
                arms=[
                    ABTestArmSummary(
                        arm_id="arm_01",
                        delivery_ids=["d1"],
                        ad_ids=["ad_1"],
                        scope_ids=["s1"],
                        poolability_status="single_delivery",
                        raw_assignment_method="rand",
                        norm_assignment_method="rand",
                        raw_changed_element="a",
                        norm_changed_element="a",
                        raw_held_fixed="b",
                        norm_held_fixed="b",
                        total_spend_usd=Decimal("100"),
                        qualifying_outcomes=0,
                        outcome_status="confirmed",
                        secondary_status="unavailable",
                    ),
                    ABTestArmSummary(
                        arm_id="arm_02",
                        delivery_ids=["d2"],
                        ad_ids=["ad_2"],
                        scope_ids=["s1"],
                        poolability_status="single_delivery",
                        raw_assignment_method="rand",
                        norm_assignment_method="rand",
                        raw_changed_element="a",
                        norm_changed_element="a",
                        raw_held_fixed="b",
                        norm_held_fixed="b",
                        total_spend_usd=Decimal("120"),
                        qualifying_outcomes=5,
                        outcome_status="confirmed",
                        secondary_status="unavailable",
                    ),
                ],
            )
        )
    assert len(caught) == 0


def test_review_fix_round_2_campaign_rule_precedence_and_minors(tmp_path: Path) -> None:
    """Verify CampaignRule overrides of signed_contribution_per_order_usd win over ActiveAdLimitRecord."""
    pkg59 = run_data_foundation_graph("case_59", cache_dir=tmp_path)
    # case_59 ad_102 has ActiveAdLimitRecord signed_contribution_per_order_usd=$6.30; override to $15.00
    override_rule = CampaignRule(
        rule_id="rule_override_102",
        source_id="src_override",
        rule_type="financial_formula",
        description="Override ad_102 signed contribution to $15.00",
        effective_on=pkg59.as_of,
        reported_on=pkg59.as_of,
        parameters={"ad_id": "ad_102", "signed_contribution_per_order_usd": "15.00"},
    )
    zero_cap_rule = CampaignRule(
        rule_id="rule_zero_cap",
        source_id="src_cap",
        rule_type="shared_cap",
        description="Zero shared cap",
        effective_on=pkg59.as_of,
        reported_on=pkg59.as_of,
        parameters={"ad_ids": ["ad_101", "ad_102"], "effective_cap_usd": 0},
    )
    noop_rule = CampaignRule(
        rule_id="rule_noop_other",
        source_id="src_noop",
        rule_type="other",
        description="Informational rule",
        effective_on=pkg59.as_of,
        reported_on=pkg59.as_of,
        parameters={},
    )
    fin = evaluate_campaign_financials(
        pkg59, campaign_rules=[override_rule, zero_cap_rule, noop_rule]
    )
    assert "rule_override_102" in fin.applied_rule_ids
    assert "rule_zero_cap" in fin.applied_rule_ids
    assert "rule_noop_other" not in fin.applied_rule_ids

    eval_102 = next(
        e for e in fin.variant_evaluations if e.scope_id == "scope_340" and e.ad_id == "ad_102"
    )
    assert eval_102.unit_value_used_usd == Decimal("15.00")
    assert eval_102.net_unit_value_usd == Decimal("14.45")
    # 28 * 14.45 - 135 = 404.60 - 135 = 269.60 (beats ad_101's 46.65!)
    assert eval_102.projected_net_value_usd == Decimal("269.60")
    assert fin.recommended_mutually_exclusive_winner is not None
    assert fin.recommended_mutually_exclusive_winner.ad_id == "ad_102"

    # Explicit 0 cap preserved
    assert fin.shared_cap_evaluation is not None
    assert fin.shared_cap_evaluation.effective_cap_usd == Decimal("0")

    # Computed total_days without start_date_text marks deadline check incomplete -> feasible=False
    pkg50 = run_data_foundation_graph("case_50", cache_dir=tmp_path)
    slot_computed_days = SlotSpec(
        slot_name="Missing Start Date",
        source_limit_id="ad-limit_y",
        ad_id="ad_01",
        scope_id="scope_287",
        total_test_cost_usd=Decimal("20"),
        delivery_days_needed=2,
        review_days_after_delivery=2,
        total_days_needed=None,
        start_date_text=None,
    )
    pkg50_days = pkg50.model_copy(
        update={"instructions": pkg50.instructions.model_copy(update={"test_slot_specs": [slot_computed_days]})}
    )
    fin50_days = evaluate_campaign_financials(pkg50_days, planned_rollout_spend_usd=Decimal("100"))
    assert fin50_days.test_slot_evaluations[0].total_days_needed == 4
    assert fin50_days.test_slot_evaluations[0].fits_deadline is None
    assert fin50_days.test_slot_evaluations[0].feasible is False
