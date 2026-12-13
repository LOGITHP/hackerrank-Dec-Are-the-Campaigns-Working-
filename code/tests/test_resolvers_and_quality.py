"""Tests for deterministic temporal cutoffs, snapshot precedence, pooling, and capacities."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

from data_foundation.config import CACHE_DIR, DATASET_DIR, NORMALIZED_DB_PATH
from data_foundation.graph import run_data_foundation_graph
from data_foundation.ingestion import sync_dataset
from data_foundation.resolvers import resolve_outcome_snapshots_for_delivery


def test_case_01_starbucks_cutoff_null_language_and_ab_test(tmp_path: Path):
    pkg = run_data_foundation_graph("case_01", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    assert pkg.request.budget_usd == Decimal("180.0")
    assert all(s.norm_language is None for s in pkg.eligible_scopes)

    by_sa = {(s.scope_id, s.ad_id): s for s in pkg.variant_scope_summaries}
    assert by_sa[("scope_110", "ad_12")].effective_max_spend_usd == Decimal("55.0")
    assert by_sa[("scope_110", "ad_12")].remaining_capacity == 12
    assert by_sa[("scope_110", "ad_12")].bookable is True
    assert by_sa[("scope_110", "ad_12")].secondary_meets_limit is True
    assert by_sa[("scope_110", "ad_13")].secondary_meets_limit is False
    assert by_sa[("scope_29", "ad_12")].primary_status == "confirmed"
    assert by_sa[("scope_29", "ad_12")].secondary_status == "pending"
    assert by_sa[("scope_29", "ad_12")].secondary_meets_limit is None

    assert len(pkg.ab_comparisons) == 1
    assert pkg.ab_comparisons[0].comparison_id == "ab-test_01"
    assert pkg.ab_comparisons[0].poolability_status == "single_delivery"


def test_case_02_ikea_scope_collision_disambiguation(tmp_path: Path):
    pkg = run_data_foundation_graph("case_02", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    elig_ids = {s.scope_id for s in pkg.eligible_scopes}
    inelig_ids = {s.scope_id for s in pkg.ineligible_scopes}
    assert "scope_40" in elig_ids
    assert "scope_35" in inelig_ids
    s40 = next(s for s in pkg.eligible_scopes if s.scope_id == "scope_40")
    assert s40.has_market_collision is True
    assert "scope_35" in s40.collision_scope_ids


def test_case_62_effective_on_vs_reported_on_ad_limits(tmp_path: Path):
    pkg = run_data_foundation_graph("case_62", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    by_sa = {(s.scope_id, s.ad_id): s for s in pkg.variant_scope_summaries}
    cur = by_sa[("scope_674", "ad_135")]
    assert cur.effective_max_spend_usd == Decimal("0.0")
    assert cur.remaining_capacity == 0
    assert cur.bookable is False

    deliv = next(d for d in pkg.deliveries if d.scope_id == "scope_674" and d.ad_id == "ad_135")
    assert deliv.active_ad_limit is not None
    assert deliv.active_ad_limit.limit_id == "ad-limit_138"
    assert [u.limit_id for u in deliv.upcoming_ad_limits] == ["ad-limit_139"]


def test_delivery_1061_signed_reconciliation_beats_operational_export(tmp_path: Path):
    sync_dataset(dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    conn = sqlite3.connect(tmp_path / NORMALIZED_DB_PATH.name)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM outcome_reports WHERE delivery_id = 'delivery_1061'"
        ).fetchall()
    finally:
        conn.close()

    resolved, _ = resolve_outcome_snapshots_for_delivery(
        rows, as_of="2026-01-30", decision_deadline="2026-02-02"
    )
    target = next(r for r in resolved if r.event == "confirmed_eligible_kit_request")
    assert target.report_id == "outcome-report_2200"
    assert target.count == 13
    assert target.is_reconciled is True


def test_pooling_validation_ab_412_vs_ab_219(tmp_path: Path):
    pkg_pool = run_data_foundation_graph("case_412", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    assert pkg_pool.ab_comparisons[0].poolability_status == "poolable"
    arm2 = next(a for a in pkg_pool.ab_comparisons[0].arms if a.arm_id == "arm_02")
    assert arm2.total_spend_usd == Decimal("880.16")
    assert arm2.qualifying_outcomes == 192
    assert arm2.cost_per_outcome_usd == Decimal("4.58")

    pkg_nopool = run_data_foundation_graph("case_219", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    assert pkg_nopool.ab_comparisons[0].poolability_status == "not_poolable"
    arm2_np = next(a for a in pkg_nopool.ab_comparisons[0].arms if a.arm_id == "arm_02")
    assert arm2_np.total_spend_usd is None
    assert arm2_np.qualifying_outcomes is None


def test_reservation_economics_and_test_slot_extraction(tmp_path: Path):
    pkg59 = run_data_foundation_graph("case_59", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    assert pkg59.instructions.is_reservation_alternative_mode is True
    assert pkg59.instructions.reservation_rounding_rule == "floor"
    assert pkg59.instructions.signed_contribution_per_order_usd["ad_101"] == Decimal("9.20")
    assert pkg59.instructions.signed_contribution_per_order_usd["ad_102"] == Decimal("6.30")
    by_sa = {(s.scope_id, s.ad_id): s for s in pkg59.variant_scope_summaries}
    assert by_sa[("scope_340", "ad_101")].projected_outcomes_at_budget is not None
    assert by_sa[("scope_340", "ad_101")].projected_net_value_at_budget_usd is not None

    pkg433 = run_data_foundation_graph("case_433", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    slots = {s.slot_name: s for s in pkg433.instructions.test_slot_specs}
    assert slots["Standard"].total_test_cost_usd == Decimal("28")
    assert slots["Standard"].expected_result_date == "2026-02-26"
    assert slots["Standard"].fits_deadline is False
    assert slots["Accelerated"].total_test_cost_usd == Decimal("22")
    assert slots["Accelerated"].meets_recipient_capacity is True
    assert slots["Accelerated"].fits_deadline is True


def test_shared_ad_cap_and_fixed_booking_options_extraction(tmp_path: Path):
    pkg82 = run_data_foundation_graph("case_82", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    assert pkg82.instructions.shared_ad_cap is not None
    assert pkg82.instructions.shared_ad_cap.ad_ids == ["ad_135", "ad_136"]
    assert pkg82.instructions.shared_ad_cap.effective_cap_usd == Decimal("110")
    assert pkg82.instructions.shared_ad_cap.effective_on == "2026-10-05"
    assert pkg82.instructions.extraction_warnings == []

    pkg442 = run_data_foundation_graph("case_442", dataset_dir=DATASET_DIR, cache_dir=tmp_path)
    assert len(pkg442.instructions.fixed_booking_options) == 3
    bundle = next(o for o in pkg442.instructions.fixed_booking_options if "bundle" in o.option_name.lower())
    assert bundle.total_spend_usd == Decimal("100")
    assert bundle.total_qualifying_outcomes == 17
    assert pkg442.instructions.per_market_secondary_cap_pct == Decimal("12")
    assert pkg442.instructions.extraction_warnings == []
