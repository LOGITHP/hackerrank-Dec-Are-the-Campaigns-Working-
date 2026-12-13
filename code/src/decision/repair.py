"""Deterministic repair engine for invalid Allocations and Decisions."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from data_foundation.models import CaseEvidencePackage
from data_foundation.normalizer import to_decimal
from src.analytics import (
    PerformanceSummary,
    VariantFinancialEvaluation,
    VariantMetricSnapshot,
    analyze_ad_and_scope_performance,
)
from src.analytics.metric_calculator import evaluate_secondary_limit
from src.data.canonical_models import Allocation, CampaignRule, Decision
from src.decision.optimizer import (
    _variant_efficiency_rate,
    active_shared_cap_usd,
    is_variant_fundable,
    optimize_campaign_allocation,
)
from src.decision.validator import (
    extract_forbidden_temporal_source_ids,
    find_matching_fixed_option_subset,
    validate_decision_constraints,
)


def _priority_key(
    alloc: Allocation,
    variant_map: dict[tuple[str, str], VariantMetricSnapshot],
    fin_map: dict[tuple[str, str], VariantFinancialEvaluation],
    objective: str,
) -> tuple[Decimal, str, str]:
    key = (alloc.scope_id, alloc.ad_variant_id)
    v = variant_map[key]
    fin_v = fin_map.get(key)
    rate = _variant_efficiency_rate(v, fin_v, objective)
    return (-rate, alloc.scope_id, alloc.ad_variant_id)


def repair_allocation(
    allocations: list[Allocation],
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary | None = None,
    *,
    campaign_rules: list[CampaignRule] | None = None,
) -> list[Allocation]:
    """Deterministically clamp or drop invalid allocations to satisfy all hard constraints."""
    if performance is None:
        performance = analyze_ad_and_scope_performance(pkg, campaign_rules=campaign_rules)

    budget = pkg.request.budget_usd
    if budget <= Decimal("0") or not allocations:
        return []

    if pkg.instructions.fixed_booking_options:
        matched = find_matching_fixed_option_subset(allocations, pkg)
        if matched is not None:
            probe = Decision(
                case_id=pkg.case_id,
                allocations=allocations,
                unallocated_budget_usd=max(
                    Decimal("0"),
                    budget - sum((a.allocation_usd for a in allocations), Decimal("0")),
                ),
                rationale="probe",
            )
            res = validate_decision_constraints(probe, pkg, performance)
            if (
                res.gate_results.get("gate_1_eligibility")
                and res.gate_results.get("gate_2_budget_and_scope_capacity")
                and res.gate_results.get("gate_3_ad_limits")
                and res.gate_results.get("gate_5_financial_and_secondary")
            ):
                return list(allocations)
        return optimize_campaign_allocation(pkg, performance)

    variant_map = {(v.scope_id, v.ad_id): v for v in performance.variant_metrics}
    fin_map = {
        (ev.scope_id, ev.ad_id): ev
        for ev in performance.financial_evaluation.variant_evaluations
    }
    scope_caps = {
        sc.scope_id: sc.effective_scope_cap_usd
        for sc in pkg.eligible_scopes
        if sc.eligible is not False and sc.effective_scope_cap_usd is not None
    }
    shared_ad_ids, shared_rem = active_shared_cap_usd(performance)

    is_res_mode = pkg.instructions.is_reservation_alternative_mode
    deduped: dict[tuple[str, str], Allocation] = {}
    for alloc in allocations:
        key = (alloc.scope_id, alloc.ad_variant_id)
        if key in deduped or alloc.allocation_usd <= Decimal("0"):
            continue
        v = variant_map.get(key)
        if v is None:
            continue
        fin_v = fin_map.get(key)
        fundable, _ = is_variant_fundable(v, fin_v, pkg)
        if not fundable:
            continue

        target_amt = alloc.allocation_usd
        assert v.effective_max_spend_usd is not None
        if v.is_indivisible_block and v.indivisible_block_price_usd is not None:
            target_amt = v.indivisible_block_price_usd
        elif is_res_mode:
            target_amt = (
                fin_v.quoted_spend_usd
                if fin_v is not None and fin_v.quoted_spend_usd is not None
                else min(budget, v.effective_max_spend_usd)
            )
        else:
            target_amt = min(target_amt, v.effective_max_spend_usd)

        if target_amt > Decimal("0"):
            deduped[key] = alloc.model_copy(update={"allocation_usd": target_amt})

    ordered = sorted(
        deduped.values(),
        key=lambda a: _priority_key(a, variant_map, fin_map, pkg.request.objective),
    )

    # Enforce mutual exclusivity if reservation mode or indivisible blocks exist.
    used_exclusive = False
    rem_budget = budget
    rem_scope = dict(scope_caps)
    repaired: list[Allocation] = []

    for alloc in ordered:
        key = (alloc.scope_id, alloc.ad_variant_id)
        v = variant_map[key]
        is_exclusive = v.is_indivisible_block or is_res_mode
        if is_exclusive and used_exclusive:
            continue

        cap_allowed = alloc.allocation_usd
        if alloc.scope_id in rem_scope:
            cap_allowed = min(cap_allowed, rem_scope[alloc.scope_id])
        if alloc.ad_variant_id in shared_ad_ids and shared_rem is not None:
            cap_allowed = min(cap_allowed, shared_rem)
        cap_allowed = min(cap_allowed, rem_budget)

        if is_exclusive and cap_allowed < alloc.allocation_usd:
            continue
        if cap_allowed <= Decimal("0"):
            continue

        if is_exclusive:
            used_exclusive = True
        rem_budget -= cap_allowed
        if alloc.scope_id in rem_scope:
            rem_scope[alloc.scope_id] -= cap_allowed
        if alloc.ad_variant_id in shared_ad_ids and shared_rem is not None:
            shared_rem -= cap_allowed

        repaired.append(alloc.model_copy(update={"allocation_usd": cap_allowed}))

    return repaired


_VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def _sanitize_decision_metrics(
    metrics: list[dict[str, Any]],
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
) -> list[dict[str, Any]]:
    """Deterministically repair malformed or incomplete decision_metrics rows."""
    variant_map = {(v.scope_id, v.ad_id): v for v in performance.variant_metrics}
    cleaned: list[dict[str, Any]] = []
    for dm in metrics:
        if not isinstance(dm, dict):
            continue
        ad_id = dm.get("ad_variant_id")
        raw_scope = dm.get("scope")
        scope_id = (
            raw_scope.get("scope_id")
            if isinstance(raw_scope, dict)
            else dm.get("scope_id")
        )
        if not isinstance(ad_id, str) or not ad_id.strip():
            continue
        if not isinstance(scope_id, str) or not scope_id.strip():
            continue

        v = variant_map.get((scope_id, ad_id))
        item = dict(dm)
        item["ad_variant_id"] = ad_id
        scope_obj = dict(raw_scope) if isinstance(raw_scope, dict) else {}
        scope_obj["scope_id"] = scope_id
        item["scope"] = scope_obj

        raw_p = item.get("primary") if isinstance(item.get("primary"), dict) else {}
        p_upd = dict(raw_p)
        p_status = p_upd.get("status")
        if p_status not in _VALID_METRIC_STATUSES:
            p_status = v.primary_status if v is not None else "unavailable"
        p_upd["status"] = p_status
        if not p_upd.get("name"):
            p_upd["name"] = v.primary_metric_name if v is not None else pkg.request.objective
        if not p_upd.get("unit"):
            p_upd["unit"] = (
                v.primary_metric_unit
                if v is not None
                else ("count" if pkg.request.objective == "max_confirmed_outcomes" else "USD")
            )
        if p_status == "pending":
            p_upd["value"] = None
        elif p_status == "confirmed" and p_upd.get("value") is None:
            p_upd["value"] = (
                v.primary_metric_value
                if v is not None and v.primary_metric_value is not None
                else 0
            )
        elif "value" not in p_upd:
            p_upd["value"] = None
        item["primary"] = p_upd

        raw_s = item.get("secondary") if isinstance(item.get("secondary"), dict) else {}
        s_upd = dict(raw_s)
        s_status = s_upd.get("status")
        if s_status not in _VALID_METRIC_STATUSES:
            s_status = v.secondary_status if v is not None else "unavailable"
        s_upd["status"] = s_status
        if not s_upd.get("name"):
            s_upd["name"] = (
                v.secondary_metric_name if v is not None else pkg.request.secondary_metric
            )
        if not s_upd.get("unit"):
            s_upd["unit"] = "percent"
        s_op = s_upd.get("operator")
        if s_op not in {"<=", ">="}:
            s_op = pkg.request.secondary_operator
        s_upd["operator"] = s_op
        if s_upd.get("limit") is None:
            s_upd["limit"] = pkg.request.secondary_limit_pct

        if s_status == "pending":
            s_upd["value"] = None
            s_upd["meets_limit"] = None
        elif s_status == "confirmed":
            if s_upd.get("value") is None:
                s_upd["value"] = (
                    v.secondary_rate_pct
                    if v is not None and v.secondary_rate_pct is not None
                    else 0
                )
            if not isinstance(s_upd.get("meets_limit"), bool):
                if v is not None and isinstance(v.secondary_meets_limit, bool):
                    s_upd["meets_limit"] = v.secondary_meets_limit
                else:
                    val_dec = to_decimal(str(s_upd["value"]), field_name="secondary.value")
                    lim_dec = to_decimal(str(s_upd["limit"]), field_name="secondary.limit")
                    computed = (
                        evaluate_secondary_limit(val_dec, s_op, lim_dec)
                        if val_dec is not None and lim_dec is not None
                        else None
                    )
                    s_upd["meets_limit"] = bool(computed) if computed is not None else False
        else:
            s_upd.setdefault("value", None)
            s_upd.setdefault("meets_limit", None)
        item["secondary"] = s_upd

        cleaned.append(item)
    return cleaned


def repair_invalid_decision(
    decision: Decision,
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary | None = None,
    *,
    campaign_rules: list[CampaignRule] | None = None,
    forbidden_source_ids: set[str] | None = None,
) -> Decision:
    """Repair allocations, budget reconciliation, temporal leaks, and schema issues."""
    if performance is None:
        performance = analyze_ad_and_scope_performance(pkg, campaign_rules=campaign_rules)

    repaired_allocs = repair_allocation(
        decision.allocations, pkg, performance, campaign_rules=campaign_rules
    )
    spent = sum((a.allocation_usd for a in repaired_allocs), Decimal("0"))
    unallocated = max(Decimal("0"), pkg.request.budget_usd - spent)

    forbidden_ids = extract_forbidden_temporal_source_ids(pkg, forbidden_source_ids)
    clean_refs = [
        ref
        for ref in decision.evidence_refs
        if ref.as_of_valid
        and (ref.reported_on is None or ref.reported_on <= pkg.as_of)
        and (ref.effective_on is None or ref.effective_on <= pkg.as_of)
        and ref.source_id not in forbidden_ids
        and ref.source_id.strip() != ""
        and ref.detail.strip() != ""
    ]

    clean_creative = [
        cr
        for cr in decision.creative_recommendations
        if isinstance(cr, dict) and cr.get("source_id") not in forbidden_ids
    ]
    clean_comparisons = [
        cmp_item
        for cmp_item in decision.comparisons
        if isinstance(cmp_item, dict) and cmp_item.get("comparison_id") not in forbidden_ids
    ]
    clean_metrics = _sanitize_decision_metrics(decision.decision_metrics, pkg, performance)

    candidate = decision.model_copy(
        update={
            "allocations": repaired_allocs,
            "unallocated_budget_usd": unallocated,
            "decision_metrics": clean_metrics,
            "creative_recommendations": clean_creative,
            "comparisons": clean_comparisons,
            "evidence_refs": clean_refs,
        }
    )

    validation = validate_decision_constraints(
        candidate,
        pkg,
        performance,
        campaign_rules=campaign_rules,
        forbidden_source_ids=forbidden_source_ids,
    )
    if not validation.valid:
        fallback_allocs = optimize_campaign_allocation(
            pkg, performance, campaign_rules=campaign_rules
        )
        fallback_spent = sum((a.allocation_usd for a in fallback_allocs), Decimal("0"))
        candidate = candidate.model_copy(
            update={
                "allocations": fallback_allocs,
                "unallocated_budget_usd": max(
                    Decimal("0"), pkg.request.budget_usd - fallback_spent
                ),
            }
        )
        validation = validate_decision_constraints(
            candidate,
            pkg,
            performance,
            campaign_rules=campaign_rules,
            forbidden_source_ids=forbidden_source_ids,
        )

    final_validation = validation.model_copy(update={"repaired": True})
    return candidate.model_copy(update={"validation": final_validation})
