"""Tests for Task 5: OR-Tools optimizer, 6-gate validator, repair, and CSV formatter."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest

from data_foundation.evidence_builder import build_case_evidence_package_direct
from data_foundation.models import ABComparisonRecord, CaseEvidencePackage
from src.analytics import PerformanceSummary, analyze_ad_and_scope_performance
from src.data.canonical_models import Allocation, Decision, EvidenceRecord
from src.decision import (
    DecisionValidator,
    format_challenge_row,
    optimize_campaign_allocation,
    repair_allocation,
    repair_invalid_decision,
    validate_decision_constraints,
    write_output_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def _load_sample_output_map() -> dict[str, dict[str, str]]:
    with (DATASET_DIR / "sample_output.csv").open(encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _build_case(case_id: str) -> tuple[CaseEvidencePackage, PerformanceSummary]:
    pkg = build_case_evidence_package_direct(case_id)
    perf = analyze_ad_and_scope_performance(pkg)
    return pkg, perf


def _allocs_to_map(allocs: list[Allocation]) -> dict[tuple[str, str], Decimal]:
    return {(a.scope_id, a.ad_variant_id): a.allocation_usd for a in allocs}


def _sample_row_to_map(row: dict[str, str]) -> dict[tuple[str, str], Decimal]:
    items = json.loads(row["allocations_json"])
    return {
        (item["scope"]["scope_id"], item["ad_variant_id"]): Decimal(str(item["allocation_usd"]))
        for item in items
    }


@pytest.mark.parametrize(
    "case_id",
    [
        "case_01",
        "case_02",
        "case_03",
        "case_12",
        "case_13",
        "case_27",
        "case_34",
        "case_636",
        "case_637",
    ],
)
def test_optimizer_matches_sample_output_key_cases(case_id: str) -> None:
    sample_rows = _load_sample_output_map()
    expected_map = _sample_row_to_map(sample_rows[case_id])
    expected_unalloc = Decimal(sample_rows[case_id]["unallocated_budget_usd"])

    pkg, perf = _build_case(case_id)
    allocs = optimize_campaign_allocation(pkg, perf)
    actual_map = _allocs_to_map(allocs)

    assert actual_map == expected_map
    actual_unalloc = pkg.request.budget_usd - sum(
        (a.allocation_usd for a in allocs), Decimal("0")
    )
    assert actual_unalloc == expected_unalloc


def test_optimizer_matches_all_37_sample_output_cases() -> None:
    sample_rows = _load_sample_output_map()
    assert len(sample_rows) == 37

    for case_id, row in sample_rows.items():
        pkg, perf = _build_case(case_id)
        allocs = optimize_campaign_allocation(pkg, perf)
        assert _allocs_to_map(allocs) == _sample_row_to_map(row), f"Mismatch on {case_id}"
        actual_unalloc = pkg.request.budget_usd - sum(
            (a.allocation_usd for a in allocs), Decimal("0")
        )
        assert actual_unalloc == Decimal(row["unallocated_budget_usd"]), f"Unalloc mismatch on {case_id}"


def test_optimizer_handles_shared_caps_indivisible_and_bundles() -> None:
    # 1. Shared ad cap across ad_135 and ad_136 ($110 <= $125 budget) -> $72 + $38
    pkg_82, perf_82 = _build_case("case_82")
    allocs_82 = optimize_campaign_allocation(pkg_82, perf_82)
    assert _allocs_to_map(allocs_82) == {
        ("scope_1381", "ad_135"): Decimal("72"),
        ("scope_1382", "ad_136"): Decimal("38"),
    }
    assert sum((a.allocation_usd for a in allocs_82), Decimal("0")) == Decimal("110")

    # 2. Indivisible block ($131 block on ad_28 beats $62 block on ad_29)
    pkg_63, perf_63 = _build_case("case_63")
    allocs_63 = optimize_campaign_allocation(pkg_63, perf_63)
    assert _allocs_to_map(allocs_63) == {("scope_345", "ad_28"): Decimal("131")}

    # 3. Fixed booking bundles: case_293 (combined 10% cap only) vs case_442 (also 12% per-market cap)
    pkg_293, perf_293 = _build_case("case_293")
    allocs_293 = optimize_campaign_allocation(pkg_293, perf_293)
    assert _allocs_to_map(allocs_293) == {
        ("scope_291", "ad_13"): Decimal("60"),
        ("scope_292", "ad_12"): Decimal("60"),
    }

    pkg_442, perf_442 = _build_case("case_442")
    allocs_442 = optimize_campaign_allocation(pkg_442, perf_442)
    assert _allocs_to_map(allocs_442) == {
        ("scope_293", "ad_13"): Decimal("42"),
        ("scope_294", "ad_12"): Decimal("58"),
    }


def test_optimizer_net_value_reservation_and_non_positive_allocation_zero() -> None:
    # case_59: reservation alternatives, positive net value winner ad_101 at $135
    pkg_59, perf_59 = _build_case("case_59")
    allocs_59 = optimize_campaign_allocation(pkg_59, perf_59)
    assert _allocs_to_map(allocs_59) == {("scope_340", "ad_101"): Decimal("135")}

    # If outcome value is so low that all candidates have negative net value, allocate []
    low_req = pkg_59.request.model_copy(update={"outcome_value_usd": Decimal("1")})
    low_instr = pkg_59.instructions.model_copy(
        update={
            "per_ad_unit_value_usd": {"ad_101": Decimal("1"), "ad_102": Decimal("1")},
            "signed_contribution_per_order_usd": {"ad_101": Decimal("1"), "ad_102": Decimal("1")},
        }
    )
    low_deliveries = []
    for d in pkg_59.deliveries:
        upd_lim = (
            d.active_ad_limit.model_copy(update={"signed_contribution_per_order_usd": Decimal("1")})
            if d.active_ad_limit is not None
            else None
        )
        low_deliveries.append(d.model_copy(update={"active_ad_limit": upd_lim}))
    low_pkg = pkg_59.model_copy(
        update={"request": low_req, "instructions": low_instr, "deliveries": low_deliveries}
    )
    low_perf = analyze_ad_and_scope_performance(low_pkg)
    assert optimize_campaign_allocation(low_pkg, low_perf) == []


def test_optimizer_respects_min_confirmed_outcomes_required() -> None:
    # case_01 has ad_12 (8 outcomes) and ad_13 in scope_29 (15 outcomes).
    # Requiring >= 10 confirmed outcomes must exclude ad_12 ($55) and only fund ad_13 ($110).
    pkg, _ = _build_case("case_01")
    strict_instr = pkg.instructions.model_copy(update={"min_confirmed_outcomes_required": 10})
    strict_pkg = pkg.model_copy(update={"instructions": strict_instr})
    strict_perf = analyze_ad_and_scope_performance(strict_pkg)
    allocs = optimize_campaign_allocation(strict_pkg, strict_perf)
    assert _allocs_to_map(allocs) == {("scope_29", "ad_13"): Decimal("110")}


def _valid_decision_for(case_id: str) -> tuple[CaseEvidencePackage, PerformanceSummary, Decision]:
    pkg, perf = _build_case(case_id)
    allocs = optimize_campaign_allocation(pkg, perf)
    spent = sum((a.allocation_usd for a in allocs), Decimal("0"))
    unalloc = pkg.request.budget_usd - spent
    metrics = [
        {
            "ad_variant_id": v.ad_id,
            "scope": {"scope_id": v.scope_id},
            "primary": {
                "name": v.primary_metric_name,
                "value": float(v.primary_metric_value) if v.primary_metric_value is not None else None,
                "unit": v.primary_metric_unit,
                "status": v.primary_status,
            },
            "secondary": {
                "name": v.secondary_metric_name,
                "value": float(v.secondary_rate_pct) if v.secondary_rate_pct is not None else None,
                "unit": "percent",
                "status": v.secondary_status,
                "operator": pkg.request.secondary_operator,
                "limit": float(pkg.request.secondary_limit_pct),
                "meets_limit": v.secondary_meets_limit,
            },
        }
        for v in perf.variant_metrics
        if v.eligible_scope
    ]
    decision = Decision(
        case_id=case_id,
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=metrics,
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[
            EvidenceRecord(
                source_id=case_id,
                record_type="request",
                detail=f"Budget ${pkg.request.budget_usd}, cutoff {pkg.as_of}",
            )
        ],
        rationale="Deterministic allocation.",
    )
    return pkg, perf, decision


def test_validator_6_gates_catch_all_violation_classes() -> None:
    # Gate 1: ineligible scope (case_02 scope_35 is ineligible)
    pkg02, perf02, dec02 = _valid_decision_for("case_02")
    assert validate_decision_constraints(dec02, pkg02, perf02).valid is True

    bad_elig = dec02.model_copy(
        update={
            "allocations": [
                Allocation(ad_variant_id="ad_02", scope_id="scope_35", allocation_usd=Decimal("50")),
            ],
            "unallocated_budget_usd": Decimal("121"),
        }
    )
    res_g1 = validate_decision_constraints(bad_elig, pkg02, perf02)
    assert res_g1.valid is False
    assert res_g1.gate_results["gate_1_eligibility"] is False

    # Gate 2: over-budget and budget reconciliation mismatch
    bad_budget = dec02.model_copy(
        update={
            "allocations": [
                Allocation(ad_variant_id="ad_05", scope_id="scope_54", allocation_usd=Decimal("100")),
                Allocation(ad_variant_id="ad_04", scope_id="scope_40", allocation_usd=Decimal("100")),
            ],
            "unallocated_budget_usd": Decimal("0"),
        }
    )
    res_g2 = validate_decision_constraints(bad_budget, pkg02, perf02)
    assert res_g2.valid is False
    assert res_g2.gate_results["gate_2_budget_and_scope_capacity"] is False

    # Gate 3: ad_limit exceeded (case_01 ad_12 capped at $55) + shared_ad_cap exceeded (case_82) + partial indivisible (case_63)
    pkg01, perf01, dec01 = _valid_decision_for("case_01")
    bad_ad_lim = dec01.model_copy(
        update={
            "allocations": [
                Allocation(ad_variant_id="ad_12", scope_id="scope_110", allocation_usd=Decimal("65")),
                Allocation(ad_variant_id="ad_13", scope_id="scope_29", allocation_usd=Decimal("110")),
            ],
            "unallocated_budget_usd": Decimal("5"),
        }
    )
    res_g3_lim = validate_decision_constraints(bad_ad_lim, pkg01, perf01)
    assert res_g3_lim.valid is False
    assert res_g3_lim.gate_results["gate_3_ad_limits"] is False

    pkg82, perf82, _ = _valid_decision_for("case_82")
    bad_shared = Decision(
        case_id="case_82",
        allocations=[
            Allocation(ad_variant_id="ad_135", scope_id="scope_1381", allocation_usd=Decimal("72")),
            Allocation(ad_variant_id="ad_136", scope_id="scope_1382", allocation_usd=Decimal("53")),
        ],
        unallocated_budget_usd=Decimal("0"),
        rationale="Over shared cap.",
    )
    res_g3_shared = validate_decision_constraints(bad_shared, pkg82, perf82)
    assert res_g3_shared.valid is False
    assert res_g3_shared.gate_results["gate_3_ad_limits"] is False

    pkg63, perf63, _ = _valid_decision_for("case_63")
    bad_indiv = Decision(
        case_id="case_63",
        allocations=[
            Allocation(ad_variant_id="ad_28", scope_id="scope_345", allocation_usd=Decimal("100")),
        ],
        unallocated_budget_usd=Decimal("45"),
        rationale="Partial indivisible.",
    )
    res_g3_indiv = validate_decision_constraints(bad_indiv, pkg63, perf63)
    assert res_g3_indiv.valid is False
    assert res_g3_indiv.gate_results["gate_3_ad_limits"] is False

    # Gate 4: future-leaked source_id in evidence_refs (e.g. upcoming limit or future audit source_id)
    future_ids = [
        a.source_id for a in pkg01.audit_trail if a.source_id and ("future" in a.code or "upcoming" in a.code)
    ]
    assert future_ids, "Expected at least one future/upcoming excluded source_id in case_01"
    bad_temporal = dec01.model_copy(
        update={
            "evidence_refs": [
                *dec01.evidence_refs,
                EvidenceRecord(
                    source_id=future_ids[0],
                    record_type="secondary_metric",
                    detail="Future report leaked",
                    as_of_valid=True,
                ),
            ]
        }
    )
    res_g4 = validate_decision_constraints(bad_temporal, pkg01, perf01)
    assert res_g4.valid is False
    assert res_g4.gate_results["gate_4_temporal_validity"] is False

    # Gate 5: funding an ad that fails secondary limit (case_01 scope_110/ad_13 has 12% > 10%)
    bad_sec = dec01.model_copy(
        update={
            "allocations": [
                Allocation(ad_variant_id="ad_13", scope_id="scope_110", allocation_usd=Decimal("70")),
                Allocation(ad_variant_id="ad_13", scope_id="scope_29", allocation_usd=Decimal("110")),
            ],
            "unallocated_budget_usd": Decimal("0"),
        }
    )
    res_g5 = validate_decision_constraints(bad_sec, pkg01, perf01)
    assert res_g5.valid is False
    assert res_g5.gate_results["gate_5_financial_and_secondary"] is False

    # Gate 6: output schema compliance (confirmed metric with None instead of 0, or pending metric with non-None value)
    bad_schema = dec01.model_copy(
        update={
            "decision_metrics": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "primary": {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 4,
                        "unit": "percent",
                        "status": "pending",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": None,
                    },
                }
            ]
        }
    )
    res_g6 = DecisionValidator().validate(bad_schema, pkg01, perf01)
    assert res_g6.valid is False
    assert res_g6.gate_results["gate_6_output_schema"] is False


def test_repair_allocation_and_invalid_decision() -> None:
    # Over-cap + ineligible + failing secondary + future source_id in case_01
    pkg01, perf01, dec01 = _valid_decision_for("case_01")
    dirty_allocs = [
        Allocation(ad_variant_id="ad_12", scope_id="scope_110", allocation_usd=Decimal("90")),  # clamp to 55
        Allocation(ad_variant_id="ad_13", scope_id="scope_110", allocation_usd=Decimal("70")),  # drop (fails secondary)
        Allocation(ad_variant_id="ad_13", scope_id="scope_29", allocation_usd=Decimal("150")),  # clamp to 110
    ]
    repaired_allocs = repair_allocation(dirty_allocs, pkg01, perf01)
    assert _allocs_to_map(repaired_allocs) == {
        ("scope_110", "ad_12"): Decimal("55"),
        ("scope_29", "ad_13"): Decimal("110"),
    }

    future_ids = [
        a.source_id for a in pkg01.audit_trail if a.source_id and ("future" in a.code or "upcoming" in a.code)
    ]
    dirty_decision = dec01.model_copy(
        update={
            "allocations": dirty_allocs,
            "unallocated_budget_usd": Decimal("0"),
            "evidence_refs": [
                *dec01.evidence_refs,
                EvidenceRecord(
                    source_id=future_ids[0],
                    record_type="secondary_metric",
                    detail="Leaked future row",
                ),
            ],
        }
    )
    repaired = repair_invalid_decision(dirty_decision, pkg01, perf01)
    assert repaired.validation is not None
    assert repaired.validation.valid is True
    assert repaired.validation.repaired is True
    assert repaired.unallocated_budget_usd == Decimal("15")
    assert all(ref.source_id != future_ids[0] for ref in repaired.evidence_refs)

    # Shared cap repair on case_82
    pkg82, perf82, _ = _valid_decision_for("case_82")
    over_shared = [
        Allocation(ad_variant_id="ad_135", scope_id="scope_1381", allocation_usd=Decimal("72")),
        Allocation(ad_variant_id="ad_136", scope_id="scope_1382", allocation_usd=Decimal("53")),
    ]
    repaired_82 = repair_allocation(over_shared, pkg82, perf82)
    assert _allocs_to_map(repaired_82) == {
        ("scope_1381", "ad_135"): Decimal("72"),
        ("scope_1382", "ad_136"): Decimal("38"),
    }


def test_format_challenge_row_and_write_output_csv(tmp_path: Path) -> None:
    pkg01, perf01, dec01 = _valid_decision_for("case_01")
    # Include a measured zero metric and a pending null metric
    dec_with_zero_and_pending = dec01.model_copy(
        update={
            "decision_metrics": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "primary": {"name": "cost_per_outcome", "value": 9, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": True,
                    },
                },
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_29"},
                    "primary": {"name": "cost_per_outcome", "value": 10, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": None,
                        "unit": "percent",
                        "status": "pending",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": None,
                    },
                },
            ],
            "creative_recommendations": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "video opening",
                    "proposed_change": "Open with “Order ahead in the app.”",
                    "reference": "00:03–00:04",
                }
            ],
        }
    )
    row = format_challenge_row(dec_with_zero_and_pending)
    expected_headers = [
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]
    assert list(row.keys()) == expected_headers
    assert row["case_id"] == "case_01"
    assert row["unallocated_budget_usd"] == "15"
    # Compact JSON (no spaces after , or : outside quoted strings) and single-line
    assert ", " not in row["allocations_json"]
    assert ": " not in row["allocations_json"]
    assert "\n" not in row["allocations_json"]
    assert json.loads(row["allocations_json"]) == [
        a.to_output_dict() for a in dec_with_zero_and_pending.allocations
    ]
    assert '"value":0,' in row["decision_metrics_json"]
    assert '"value":null,' in row["decision_metrics_json"]
    assert "“Order ahead in the app.”" in row["creative_recommendations_json"]

    out_path = tmp_path / "output.csv"
    write_output_csv([row], out_path)
    raw_bytes = out_path.read_bytes()
    assert b"\r\n" not in raw_bytes  # LF only
    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()
    assert lines[0] == ",".join(expected_headers)
    with out_path.open(encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert len(parsed) == 1
    assert parsed[0] == row


def test_validator_and_repair_edge_cases() -> None:
    # 1. case_442: standalone Seattle video + Boston text violates 12% per-market cap (Gate 5)
    #    and repair_invalid_decision falls back to Two-market bundle ($42 + $58).
    pkg442, perf442, _ = _valid_decision_for("case_442")
    bad_442 = Decision(
        case_id="case_442",
        allocations=[
            Allocation(ad_variant_id="ad_13", scope_id="scope_293", allocation_usd=Decimal("60")),
            Allocation(ad_variant_id="ad_12", scope_id="scope_294", allocation_usd=Decimal("60")),
        ],
        unallocated_budget_usd=Decimal("0"),
        rationale="Standalone violates 12% per-market cap.",
    )
    res_442 = validate_decision_constraints(bad_442, pkg442, perf442)
    assert res_442.valid is False
    assert res_442.gate_results["gate_5_financial_and_secondary"] is False

    rep_442 = repair_invalid_decision(bad_442, pkg442, perf442)
    assert rep_442.validation is not None and rep_442.validation.valid is True
    assert _allocs_to_map(rep_442.allocations) == {
        ("scope_293", "ad_13"): Decimal("42"),
        ("scope_294", "ad_12"): Decimal("58"),
    }
    assert rep_442.unallocated_budget_usd == Decimal("20")

    # 2. case_63: partial indivisible block ($100) + duplicate second block repaired to $131 single block
    pkg63, perf63, _ = _valid_decision_for("case_63")
    dirty_63 = [
        Allocation(ad_variant_id="ad_28", scope_id="scope_345", allocation_usd=Decimal("100")),
        Allocation(ad_variant_id="ad_29", scope_id="scope_345", allocation_usd=Decimal("62")),
    ]
    rep_63 = repair_allocation(dirty_63, pkg63, perf63)
    assert _allocs_to_map(rep_63) == {("scope_345", "ad_28"): Decimal("131")}

    # 3. Gate 4 catches creative_recommendation citing future source_id and EvidenceRecord with reported_on > as_of
    pkg01, perf01, dec01 = _valid_decision_for("case_01")
    future_ids = [
        a.source_id for a in pkg01.audit_trail if a.source_id and ("future" in a.code or "upcoming" in a.code)
    ]
    bad_cr_temporal = dec01.model_copy(
        update={
            "creative_recommendations": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "opening",
                    "proposed_change": "Edit opener",
                    "source_id": future_ids[0],
                }
            ],
            "evidence_refs": [
                *dec01.evidence_refs,
                EvidenceRecord(
                    source_id="manual_future_ref",
                    record_type="outcome_report",
                    detail="Future report",
                    reported_on="2099-01-01",
                ),
            ],
        }
    )
    res_cr = validate_decision_constraints(bad_cr_temporal, pkg01, perf01)
    assert res_cr.valid is False
    assert res_cr.gate_results["gate_4_temporal_validity"] is False

    rep_cr = repair_invalid_decision(bad_cr_temporal, pkg01, perf01)
    assert rep_cr.validation is not None and rep_cr.validation.valid is True
    assert rep_cr.creative_recommendations == []
    assert all(ref.source_id != "manual_future_ref" for ref in rep_cr.evidence_refs)


def test_indivisible_cost_per_outcome_picks_lowest_cpo_not_highest_spend() -> None:
    pkg63, perf63 = _build_case("case_63")
    cpo_pkg = pkg63.model_copy(
        update={"request": pkg63.request.model_copy(update={"objective": "cost_per_outcome"})}
    )
    # Give cheaper block ad_29 ($62) higher efficiency (opd=0.35, CPO~$2.86)
    # than expensive block ad_28 ($131, opd=0.20, CPO=$5.00).
    tweaked_variants = []
    for v in perf63.variant_metrics:
        if v.scope_id == "scope_345" and v.ad_id == "ad_28":
            tweaked_variants.append(
                v.model_copy(
                    update={
                        "total_spend_usd": Decimal("100"),
                        "total_qualifying_outcomes": 20,
                        "cost_per_outcome_usd": Decimal("5.00"),
                        "outcomes_per_dollar": Decimal("0.2000"),
                        "primary_metric_name": "cost_per_outcome",
                        "primary_metric_value": Decimal("5.00"),
                    }
                )
            )
        elif v.scope_id == "scope_345" and v.ad_id == "ad_29":
            tweaked_variants.append(
                v.model_copy(
                    update={
                        "total_spend_usd": Decimal("100"),
                        "total_qualifying_outcomes": 35,
                        "cost_per_outcome_usd": Decimal("2.86"),
                        "outcomes_per_dollar": Decimal("0.3500"),
                        "primary_metric_name": "cost_per_outcome",
                        "primary_metric_value": Decimal("2.86"),
                    }
                )
            )
        else:
            tweaked_variants.append(v)

    cpo_perf = perf63.model_copy(
        update={"objective": "cost_per_outcome", "variant_metrics": tweaked_variants}
    )
    allocs = optimize_campaign_allocation(cpo_pkg, cpo_perf)
    assert _allocs_to_map(allocs) == {("scope_345", "ad_29"): Decimal("62")}


def test_fixed_booking_objectives_pooling_and_min_outcomes() -> None:
    pkg293, perf293 = _build_case("case_293")

    # 1. Under cost_per_outcome, when standalone Seattle video ($60, 12 orders -> CPO $5)
    #    competes with mutually-exclusive Two-market bundle ($100, 14 orders -> CPO $7.14)
    #    and Boston text is not eligible, Seattle video wins on efficiency.
    only_two = [
        opt
        for opt in pkg293.instructions.fixed_booking_options
        if opt.option_name != "Boston text"
    ]
    two_opts = [
        opt.model_copy(update={"total_qualifying_outcomes": 14})
        if opt.option_name == "Two-market bundle"
        else opt
        for opt in only_two
    ]
    cpo_pkg = pkg293.model_copy(
        update={
            "request": pkg293.request.model_copy(
                update={"objective": "cost_per_outcome", "secondary_limit_pct": Decimal("20")}
            ),
            "instructions": pkg293.instructions.model_copy(update={"fixed_booking_options": two_opts}),
        }
    )
    cpo_perf = analyze_ad_and_scope_performance(cpo_pkg)
    allocs_cpo = optimize_campaign_allocation(cpo_pkg, cpo_perf)
    assert _allocs_to_map(allocs_cpo) == {("scope_291", "ad_13"): Decimal("60")}

    # 2. Under net_value, negative unit value yields [] and positive unit value picks best net value.
    nv_bad_pkg = pkg293.model_copy(
        update={
            "request": pkg293.request.model_copy(
                update={"objective": "net_value", "outcome_value_usd": Decimal("1")}
            )
        }
    )
    assert optimize_campaign_allocation(nv_bad_pkg) == []

    nv_good_pkg = pkg293.model_copy(
        update={
            "request": pkg293.request.model_copy(
                update={"objective": "net_value", "outcome_value_usd": Decimal("20")}
            )
        }
    )
    allocs_nv = optimize_campaign_allocation(nv_good_pkg)
    assert _allocs_to_map(allocs_nv) == {
        ("scope_291", "ad_13"): Decimal("60"),
        ("scope_292", "ad_12"): Decimal("60"),
    }

    # 3. min_confirmed_outcomes_required=15 excludes standalone options (12 and 8 < 15), leaving bundle (17).
    min_pkg = pkg293.model_copy(
        update={
            "instructions": pkg293.instructions.model_copy(
                update={"min_confirmed_outcomes_required": 15}
            )
        }
    )
    allocs_min = optimize_campaign_allocation(min_pkg, analyze_ad_and_scope_performance(min_pkg))
    assert _allocs_to_map(allocs_min) == {
        ("scope_291", "ad_13"): Decimal("42"),
        ("scope_292", "ad_12"): Decimal("58"),
    }

    # 4. Component with metrics_blocked_by_pooling=True or missing from variant_metrics is rejected.
    blocked_variants = [
        v.model_copy(update={"metrics_blocked_by_pooling": True})
        if (v.scope_id, v.ad_id) == ("scope_291", "ad_13")
        else v
        for v in perf293.variant_metrics
    ]
    blocked_perf = perf293.model_copy(update={"variant_metrics": blocked_variants})
    allocs_blocked = optimize_campaign_allocation(pkg293, blocked_perf)
    assert _allocs_to_map(allocs_blocked) == {("scope_292", "ad_12"): Decimal("60")}

    missing_perf = perf293.model_copy(
        update={
            "variant_metrics": [
                v for v in perf293.variant_metrics if (v.scope_id, v.ad_id) != ("scope_291", "ad_13")
            ]
        }
    )
    allocs_missing = optimize_campaign_allocation(pkg293, missing_perf)
    assert _allocs_to_map(allocs_missing) == {("scope_292", "ad_12"): Decimal("60")}


def test_validator_gate3_reservation_and_gate4_future_ab_comparison() -> None:
    # Gate 3 reservation quoted_spend alignment and Decimal("0") cap handling
    pkg59, perf59, dec59 = _valid_decision_for("case_59")
    assert validate_decision_constraints(dec59, pkg59, perf59).valid is True

    # If effective_max_spend_usd is Decimal("0") and quoted_spend_usd is None, Gate 3 must expect $0 (not budget_usd)
    zero_variants = [
        v.model_copy(update={"effective_max_spend_usd": Decimal("0")})
        if (v.scope_id, v.ad_id) == ("scope_340", "ad_101")
        else v
        for v in perf59.variant_metrics
    ]
    zero_fin = [
        ev.model_copy(update={"quoted_spend_usd": None, "effective_max_spend_usd": Decimal("0")})
        if (ev.scope_id, ev.ad_id) == ("scope_340", "ad_101")
        else ev
        for ev in perf59.financial_evaluation.variant_evaluations
    ]
    zero_perf = perf59.model_copy(
        update={
            "variant_metrics": zero_variants,
            "financial_evaluation": perf59.financial_evaluation.model_copy(
                update={"variant_evaluations": zero_fin}
            ),
        }
    )
    res_zero = validate_decision_constraints(dec59, pkg59, zero_perf)
    assert res_zero.gate_results["gate_3_ad_limits"] is False
    assert any("expected full reservation price $0" in err for err in res_zero.errors)

    # Gate 4 catches future ABComparisonRecord (reported_on > pkg.as_of)
    pkg01, perf01, dec01 = _valid_decision_for("case_01")
    future_ab = ABComparisonRecord(
        comparison_id="ab-test_future_99",
        reported_on="2099-12-31",
        poolability_status="single_delivery",
        arms=[],
    )
    pkg_future_ab = pkg01.model_copy(
        update={"ab_comparisons": [*pkg01.ab_comparisons, future_ab]}
    )
    bad_ab_dec = dec01.model_copy(
        update={
            "evidence_refs": [
                *dec01.evidence_refs,
                EvidenceRecord(
                    source_id="ab-test_future_99",
                    record_type="ab_test",
                    detail="Future AB test",
                ),
            ]
        }
    )
    res_ab = validate_decision_constraints(bad_ab_dec, pkg_future_ab, perf01)
    assert res_ab.valid is False
    assert res_ab.gate_results["gate_4_temporal_validity"] is False


def test_repair_reconstructs_incomplete_decision_metrics_for_gate6() -> None:
    pkg01, perf01, dec01 = _valid_decision_for("case_01")
    malformed_dec = dec01.model_copy(
        update={
            "decision_metrics": [
                {
                    "ad_variant_id": "ad_12",
                    "scope_id": "scope_110",  # missing nested scope dict
                    "primary": {"status": "confirmed", "value": None},  # missing name, unit; None value
                    "secondary": {"status": "confirmed"},  # missing name, unit, operator, limit, value, meets_limit
                },
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_29"},
                    "primary": {},  # completely empty primary
                    "secondary": {"status": "pending", "value": 99, "meets_limit": True},  # pending with values
                },
                {"bad": "unidentifiable"},  # dropped
            ]
        }
    )
    pre_val = validate_decision_constraints(malformed_dec, pkg01, perf01)
    assert pre_val.valid is False
    assert pre_val.gate_results["gate_6_output_schema"] is False

    repaired = repair_invalid_decision(malformed_dec, pkg01, perf01)
    assert repaired.validation is not None
    assert repaired.validation.valid is True
    assert repaired.validation.repaired is True
    assert repaired.validation.gate_results["gate_6_output_schema"] is True
    assert len(repaired.decision_metrics) == 2

    m0 = repaired.decision_metrics[0]
    assert m0["scope"] == {"scope_id": "scope_110"}
    assert m0["primary"]["name"] == "cost_per_outcome"
    assert m0["primary"]["unit"] == "USD"
    assert m0["primary"]["value"] == Decimal("9.00")
    assert m0["secondary"]["operator"] == "<="
    assert m0["secondary"]["limit"] == Decimal("10.0")
    assert m0["secondary"]["meets_limit"] is True

    m1 = repaired.decision_metrics[1]
    assert m1["secondary"]["status"] == "pending"
    assert m1["secondary"]["value"] is None
    assert m1["secondary"]["meets_limit"] is None


