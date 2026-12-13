"""Deterministic 6-gate DecisionValidator enforcing eligibility, caps, temporal, financial, and schema rules."""

from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal

from data_foundation.models import CaseEvidencePackage, FixedBookingOption
from data_foundation.normalizer import normalize_matching_text
from src.analytics import (
    PerformanceSummary,
    VariantFinancialEvaluation,
    VariantMetricSnapshot,
    analyze_ad_and_scope_performance,
)
from src.analytics.metric_calculator import evaluate_secondary_limit, round_decimal
from src.data.canonical_models import Allocation, CampaignRule, Decision, ValidationResult
from src.decision.optimizer import (
    _variant_efficiency_rate,
    resolve_fixed_option_scope_id,
    to_cents,
)
from src.decision.output_formatter import OUTPUT_CSV_COLUMNS, format_challenge_row


def extract_forbidden_temporal_source_ids(
    pkg: CaseEvidencePackage,
    extra_forbidden: set[str] | None = None,
) -> set[str]:
    """Collect all future-reported or not-yet-effective source_ids that must never be cited."""
    forbidden: set[str] = set(extra_forbidden or set())
    for ev in pkg.audit_trail:
        if ev.source_id and (
            ev.code.startswith("future_")
            or ev.code
            in {
                "upcoming_ad_limit_not_yet_effective",
                "excluded_future_reported",
                "held_upcoming_not_effective",
            }
        ):
            forbidden.add(ev.source_id)

    for d in (*pkg.deliveries, *pkg.peer_deliveries):
        for up in d.upcoming_ad_limits:
            forbidden.add(up.limit_id)

    for ab in pkg.ab_comparisons:
        if ab.reported_on > pkg.as_of:
            forbidden.add(ab.comparison_id)
    return forbidden


def find_matching_fixed_option_subset(
    allocations: list[Allocation],
    pkg: CaseEvidencePackage,
) -> list[FixedBookingOption] | None:
    """Find a valid non-overlapping subset of FixedBookingOptions matching allocations exactly."""
    options = list(pkg.instructions.fixed_booking_options)
    if not options:
        return None
    if not allocations:
        return []

    target = {
        (a.scope_id, a.ad_variant_id): to_cents(a.allocation_usd)
        for a in allocations
    }
    n = len(options)
    opt_maps: list[dict[tuple[str, str], int] | None] = []
    for opt in options:
        comp_map: dict[tuple[str, str], int] = {}
        valid = True
        for comp in opt.components:
            sid = resolve_fixed_option_scope_id(comp.market_label, pkg)
            if sid is None:
                valid = False
                break
            key = (sid, comp.ad_id)
            comp_map[key] = comp_map.get(key, 0) + to_cents(comp.spend_usd)
        opt_maps.append(comp_map if valid else None)

    for mask in range(1, 1 << n):
        chosen = [options[i] for i in range(n) if mask & (1 << i)]
        chosen_maps = [opt_maps[i] for i in range(n) if mask & (1 << i)]
        if any(m is None for m in chosen_maps):
            continue
        chosen_names = {o.option_name for o in chosen}
        if any(name in chosen_names for o in chosen for name in o.overlaps_with):
            continue
        combined: dict[tuple[str, str], int] = {}
        for m in chosen_maps:
            assert m is not None
            for k, v in m.items():
                combined[k] = combined.get(k, 0) + v
        if combined == target:
            return chosen
    return None


class DecisionValidator:
    """Validates candidate Decisions across 6 deterministic verification gates."""

    def validate(
        self,
        decision: Decision,
        pkg: CaseEvidencePackage,
        performance: PerformanceSummary | None = None,
        *,
        campaign_rules: list[CampaignRule] | None = None,
        forbidden_source_ids: set[str] | None = None,
    ) -> ValidationResult:
        """Run all 6 validation gates and return a structured ValidationResult."""
        if performance is None:
            performance = analyze_ad_and_scope_performance(pkg, campaign_rules=campaign_rules)

        errors: list[str] = []
        warnings: list[str] = []
        gate_results: dict[str, bool] = {}

        eligible_scope_ids = {
            sc.scope_id for sc in pkg.eligible_scopes if sc.eligible is not False
        }
        scope_caps = {
            sc.scope_id: sc.effective_scope_cap_usd
            for sc in pkg.eligible_scopes
            if sc.eligible is not False and sc.effective_scope_cap_usd is not None
        }
        variant_map: dict[tuple[str, str], VariantMetricSnapshot] = {
            (v.scope_id, v.ad_id): v for v in performance.variant_metrics
        }
        fin_map: dict[tuple[str, str], VariantFinancialEvaluation] = {
            (ev.scope_id, ev.ad_id): ev
            for ev in performance.financial_evaluation.variant_evaluations
        }

        matched_fixed_opts: list[FixedBookingOption] | None = None
        has_fixed_opts = bool(pkg.instructions.fixed_booking_options)

        # --- Gate 1: Eligibility ---
        g1_errors: list[str] = []
        seen_pairs: set[tuple[str, str]] = set()
        for alloc in decision.allocations:
            key = (alloc.scope_id, alloc.ad_variant_id)
            if key in seen_pairs:
                g1_errors.append(f"Gate 1: duplicate allocation for {key}.")
            seen_pairs.add(key)

            if alloc.allocation_usd <= Decimal("0"):
                g1_errors.append(
                    f"Gate 1: non-positive allocation_usd={alloc.allocation_usd} for {key}."
                )
            if alloc.scope_id not in eligible_scope_ids:
                g1_errors.append(f"Gate 1: scope_id '{alloc.scope_id}' is not eligible.")

            v = variant_map.get(key)
            if v is None:
                g1_errors.append(f"Gate 1: unknown or ungrounded placement {key}.")
            else:
                if not v.eligible_scope:
                    g1_errors.append(f"Gate 1: placement {key} has eligible_scope=False.")
                if not v.bookable:
                    g1_errors.append(
                        f"Gate 1: placement {key} is not bookable ({','.join(v.non_bookable_reasons)})."
                    )
                if v.poolability_status == "not_poolable" or v.metrics_blocked_by_pooling:
                    g1_errors.append(f"Gate 1: placement {key} is blocked as not_poolable.")

        if has_fixed_opts and decision.allocations:
            matched_fixed_opts = find_matching_fixed_option_subset(decision.allocations, pkg)
            if matched_fixed_opts is None:
                g1_errors.append(
                    "Gate 1: allocations do not match a valid non-overlapping fixed_booking_options subset."
                )

        gate_results["gate_1_eligibility"] = len(g1_errors) == 0
        errors.extend(g1_errors)

        # --- Gate 2: Scope Capacity & Budget Reconciliation ---
        g2_errors: list[str] = []
        total_alloc = sum((a.allocation_usd for a in decision.allocations), Decimal("0"))
        if decision.unallocated_budget_usd < Decimal("0"):
            g2_errors.append(
                f"Gate 2: negative unallocated_budget_usd={decision.unallocated_budget_usd}."
            )
        if total_alloc > pkg.request.budget_usd:
            g2_errors.append(
                f"Gate 2: total allocated ${total_alloc} exceeds budget ${pkg.request.budget_usd}."
            )
        reconciled_sum = round_decimal(total_alloc + decision.unallocated_budget_usd)
        expected_budget = round_decimal(pkg.request.budget_usd)
        if reconciled_sum != expected_budget:
            g2_errors.append(
                f"Gate 2: budget reconciliation failed: allocated (${total_alloc}) + "
                f"unallocated (${decision.unallocated_budget_usd}) = ${reconciled_sum} != ${expected_budget}."
            )

        spend_by_scope: dict[str, Decimal] = {}
        for alloc in decision.allocations:
            spend_by_scope[alloc.scope_id] = (
                spend_by_scope.get(alloc.scope_id, Decimal("0")) + alloc.allocation_usd
            )
        for sid, s_spend in spend_by_scope.items():
            cap = scope_caps.get(sid)
            if cap is not None and s_spend > cap:
                g2_errors.append(
                    f"Gate 2: scope '{sid}' spend ${s_spend} exceeds scope cap ${cap}."
                )

        gate_results["gate_2_budget_and_scope_capacity"] = len(g2_errors) == 0
        errors.extend(g2_errors)

        # --- Gate 3: Ad Limits (max_spend, remaining_capacity, indivisible, reservation, shared_cap) ---
        g3_errors: list[str] = []
        indiv_count = 0
        res_count = 0
        for alloc in decision.allocations:
            key = (alloc.scope_id, alloc.ad_variant_id)
            v = variant_map.get(key)
            if v is None:
                continue
            if v.effective_max_spend_usd is not None and alloc.allocation_usd > v.effective_max_spend_usd:
                g3_errors.append(
                    f"Gate 3: {key} spend ${alloc.allocation_usd} exceeds ad_limit/effective cap "
                    f"${v.effective_max_spend_usd}."
                )
            if v.remaining_capacity is not None and v.remaining_capacity <= 0:
                g3_errors.append(
                    f"Gate 3: {key} has remaining_capacity={v.remaining_capacity} <= 0."
                )
            if v.is_indivisible_block:
                indiv_count += 1
                if (
                    v.indivisible_block_price_usd is not None
                    and alloc.allocation_usd != v.indivisible_block_price_usd
                ):
                    g3_errors.append(
                        f"Gate 3: indivisible block {key} funded at ${alloc.allocation_usd}, "
                        f"must equal full block price ${v.indivisible_block_price_usd}."
                    )
            if pkg.instructions.is_reservation_alternative_mode:
                res_count += 1
                fin_v = fin_map.get(key)
                if fin_v is not None and fin_v.quoted_spend_usd is not None:
                    expected_res = fin_v.quoted_spend_usd
                elif v.effective_max_spend_usd is not None:
                    expected_res = min(pkg.request.budget_usd, v.effective_max_spend_usd)
                else:
                    expected_res = pkg.request.budget_usd
                if alloc.allocation_usd != expected_res:
                    g3_errors.append(
                        f"Gate 3: reservation {key} funded at ${alloc.allocation_usd}, "
                        f"expected full reservation price ${expected_res}."
                    )

        if indiv_count > 1:
            g3_errors.append(f"Gate 3: funded {indiv_count} indivisible blocks; at most 1 allowed.")
        if pkg.instructions.is_reservation_alternative_mode and res_count > 1:
            g3_errors.append(
                f"Gate 3: funded {res_count} reservation alternatives; at most 1 allowed."
            )

        shared = performance.financial_evaluation.shared_cap_evaluation
        if shared is not None and shared.effective_on_valid and shared.effective_cap_usd is not None:
            shared_spend = sum(
                (a.allocation_usd for a in decision.allocations if a.ad_variant_id in shared.ad_ids),
                Decimal("0"),
            )
            if shared_spend > shared.effective_cap_usd:
                g3_errors.append(
                    f"Gate 3: shared_ad_cap on {shared.ad_ids} violated: "
                    f"${shared_spend} > ${shared.effective_cap_usd}."
                )

        gate_results["gate_3_ad_limits"] = len(g3_errors) == 0
        errors.extend(g3_errors)

        # --- Gate 4: Temporal Validity ---
        g4_errors: list[str] = []
        forbidden_ids = extract_forbidden_temporal_source_ids(pkg, forbidden_source_ids)
        checked_source_ids: list[str] = []

        for ref in decision.evidence_refs:
            checked_source_ids.append(ref.source_id)
            if not ref.as_of_valid:
                g4_errors.append(
                    f"Gate 4: evidence_ref '{ref.source_id}' marked as_of_valid=False."
                )
            if ref.reported_on is not None and ref.reported_on > pkg.as_of:
                g4_errors.append(
                    f"Gate 4: evidence_ref '{ref.source_id}' reported_on={ref.reported_on} > as_of={pkg.as_of}."
                )
            if ref.effective_on is not None and ref.effective_on > pkg.as_of:
                g4_errors.append(
                    f"Gate 4: evidence_ref '{ref.source_id}' effective_on={ref.effective_on} > as_of={pkg.as_of}."
                )
            if ref.source_id in forbidden_ids:
                g4_errors.append(
                    f"Gate 4: evidence_ref '{ref.source_id}' belongs to future-reported or non-effective record."
                )

        for cr in decision.creative_recommendations:
            sid = cr.get("source_id")
            if isinstance(sid, str) and sid:
                checked_source_ids.append(sid)
                if sid in forbidden_ids:
                    g4_errors.append(
                        f"Gate 4: creative_recommendation cites future/non-effective source_id '{sid}'."
                    )

        for cmp_item in decision.comparisons:
            cid = cmp_item.get("comparison_id")
            if isinstance(cid, str) and cid:
                checked_source_ids.append(cid)
                if cid in forbidden_ids:
                    g4_errors.append(
                        f"Gate 4: comparison cites future/non-effective comparison_id '{cid}'."
                    )

        gate_results["gate_4_temporal_validity"] = len(g4_errors) == 0
        errors.extend(g4_errors)

        # --- Gate 5: Financial & Secondary Metric Constraints ---
        g5_errors: list[str] = []
        if has_fixed_opts and decision.allocations:
            if matched_fixed_opts is not None and matched_fixed_opts:
                tot_inst = sum(o.total_installs for o in matched_fixed_opts)
                tot_uninst = sum(o.total_uninstalls for o in matched_fixed_opts)
                tot_rate = (
                    round_decimal((Decimal(tot_uninst) / Decimal(tot_inst)) * Decimal("100"))
                    if tot_inst > 0
                    else None
                )
                if (
                    evaluate_secondary_limit(
                        tot_rate,
                        pkg.request.secondary_operator,
                        pkg.request.secondary_limit_pct,
                    )
                    is not True
                ):
                    g5_errors.append(
                        f"Gate 5: fixed booking combined secondary rate {tot_rate}% fails "
                        f"{pkg.request.secondary_operator} {pkg.request.secondary_limit_pct}%."
                    )
                if pkg.instructions.per_market_secondary_cap_pct is not None:
                    mkt_stats: dict[str, list[int]] = {}
                    for o in matched_fixed_opts:
                        for c in o.components:
                            mkt = normalize_matching_text(c.market_label) or c.market_label.lower()
                            pair = mkt_stats.setdefault(mkt, [0, 0])
                            pair[0] += c.uninstalls
                            pair[1] += c.installs
                    for mkt, (u_cnt, i_cnt) in mkt_stats.items():
                        m_rate = (
                            round_decimal((Decimal(u_cnt) / Decimal(i_cnt)) * Decimal("100"))
                            if i_cnt > 0
                            else None
                        )
                        if (
                            evaluate_secondary_limit(
                                m_rate,
                                pkg.request.secondary_operator,
                                pkg.instructions.per_market_secondary_cap_pct,
                            )
                            is not True
                        ):
                            g5_errors.append(
                                f"Gate 5: fixed booking market '{mkt}' secondary rate {m_rate}% fails "
                                f"per-market cap {pkg.instructions.per_market_secondary_cap_pct}%."
                            )
        else:
            min_req = pkg.instructions.min_confirmed_outcomes_required
            for alloc in decision.allocations:
                key = (alloc.scope_id, alloc.ad_variant_id)
                v = variant_map.get(key)
                if v is None:
                    continue
                if v.primary_status != "confirmed" or v.primary_metric_value is None:
                    g5_errors.append(
                        f"Gate 5: {key} primary metric is not confirmed (status={v.primary_status})."
                    )
                if v.secondary_status != "confirmed" or v.secondary_meets_limit is not True:
                    g5_errors.append(
                        f"Gate 5: {key} secondary metric fails limit or is not settled "
                        f"(status={v.secondary_status}, meets_limit={v.secondary_meets_limit})."
                    )
                if min_req is not None and (
                    v.total_qualifying_outcomes is None or v.total_qualifying_outcomes < min_req
                ):
                    g5_errors.append(
                        f"Gate 5: {key} confirmed outcomes ({v.total_qualifying_outcomes}) < "
                        f"min_confirmed_outcomes_required ({min_req})."
                    )
                if pkg.request.objective == "net_value":
                    fin_v = fin_map.get(key)
                    net_per_d = (
                        fin_v.observed_net_value_per_dollar
                        if fin_v is not None and fin_v.observed_net_value_per_dollar is not None
                        else v.net_value_per_dollar
                    )
                    if net_per_d is None or net_per_d <= Decimal("0"):
                        g5_errors.append(
                            f"Gate 5: {key} has non-positive net_value_per_dollar ({net_per_d})."
                        )
                    if (
                        (v.is_indivisible_block or pkg.instructions.is_reservation_alternative_mode)
                        and fin_v is not None
                        and (fin_v.projected_net_value_usd is None or fin_v.projected_net_value_usd <= Decimal("0"))
                    ):
                        g5_errors.append(
                            f"Gate 5: {key} has non-positive projected_net_value_usd "
                            f"({fin_v.projected_net_value_usd})."
                        )

        gate_results["gate_5_financial_and_secondary"] = len(g5_errors) == 0
        errors.extend(g5_errors)

        # --- Gate 6: Output Schema Compliance ---
        g6_errors = _validate_output_schema(decision)
        gate_results["gate_6_output_schema"] = len(g6_errors) == 0
        errors.extend(g6_errors)

        return ValidationResult(
            valid=(len(errors) == 0),
            gate_results=gate_results,
            errors=errors,
            warnings=warnings,
            checked_source_ids=sorted(set(checked_source_ids)),
            repaired=False,
        )


def _validate_output_schema(decision: Decision) -> list[str]:
    """Verify Gate 6 output.csv 8-column and JSON cell contract compliance."""
    errors: list[str] = []
    try:
        row = format_challenge_row(decision)
    except Exception as exc:
        return [f"Gate 6: failed to serialize decision row: {exc}"]

    if tuple(row.keys()) != OUTPUT_CSV_COLUMNS:
        errors.append(
            f"Gate 6: row keys {tuple(row.keys())} do not match {OUTPUT_CSV_COLUMNS}."
        )

    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        raw = row[col]
        if "\n" in raw or "\r" in raw:
            errors.append(f"Gate 6: {col} contains newline characters.")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"Gate 6: {col} is invalid JSON: {exc}")
            continue
        if not isinstance(parsed, list):
            errors.append(f"Gate 6: {col} must serialize to a JSON array.")

    for idx, dm in enumerate(decision.decision_metrics):
        if not isinstance(dm, dict):
            errors.append(f"Gate 6: decision_metrics[{idx}] must be an object.")
            continue
        if not dm.get("ad_variant_id") or not isinstance(dm.get("scope"), dict) or not dm["scope"].get("scope_id"):
            errors.append(
                f"Gate 6: decision_metrics[{idx}] missing ad_variant_id or scope.scope_id."
            )
        for role in ("primary", "secondary"):
            block = dm.get(role)
            if not isinstance(block, dict):
                errors.append(f"Gate 6: decision_metrics[{idx}] missing '{role}' object.")
                continue
            for req_key in ("name", "value", "unit", "status"):
                if req_key not in block:
                    errors.append(
                        f"Gate 6: decision_metrics[{idx}].{role} missing '{req_key}'."
                    )
            status = block.get("status")
            val = block.get("value")
            if status == "pending" and val is not None:
                errors.append(
                    f"Gate 6: decision_metrics[{idx}].{role} is pending so value must be null, got {val!r}."
                )
            if status == "confirmed" and val is None:
                errors.append(
                    f"Gate 6: decision_metrics[{idx}].{role} is confirmed so value cannot be null (use 0 for measured zero)."
                )
            if role == "secondary":
                for sec_key in ("operator", "limit", "meets_limit"):
                    if sec_key not in block:
                        errors.append(
                            f"Gate 6: decision_metrics[{idx}].secondary missing '{sec_key}'."
                        )
                if status == "pending" and block.get("meets_limit") is not None:
                    errors.append(
                        f"Gate 6: decision_metrics[{idx}].secondary is pending so meets_limit must be null."
                    )
                if status == "confirmed" and not isinstance(block.get("meets_limit"), bool):
                    errors.append(
                        f"Gate 6: decision_metrics[{idx}].secondary is confirmed so meets_limit must be boolean."
                    )

    for idx, ref in enumerate(decision.evidence_refs):
        if not ref.source_id.strip() or not ref.detail.strip():
            errors.append(f"Gate 6: evidence_refs[{idx}] requires non-empty source_id and detail.")

    return errors


def validate_decision_constraints(
    decision: Decision,
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary | None = None,
    *,
    campaign_rules: list[CampaignRule] | None = None,
    forbidden_source_ids: set[str] | None = None,
) -> ValidationResult:
    """Validate a Decision against all 6 deterministic constraint gates."""
    return DecisionValidator().validate(
        decision,
        pkg,
        performance,
        campaign_rules=campaign_rules,
        forbidden_source_ids=forbidden_source_ids,
    )


def compute_allocation_objective_value(
    allocs: Sequence[Allocation],
    pkg: CaseEvidencePackage,
    perf: PerformanceSummary,
) -> Decimal:
    """Compute exact deterministic optimization objective value for an allocation list."""
    if not allocs:
        return Decimal("0")

    objective = pkg.request.objective
    if pkg.instructions.fixed_booking_options:
        matched = find_matching_fixed_option_subset(list(allocs), pkg)
        if matched is None:
            return Decimal("-1")
        if objective == "net_value":
            fin_by_sa = {
                (ev.scope_id, ev.ad_id): ev
                for ev in perf.financial_evaluation.variant_evaluations
            }
            vmap = {(v.scope_id, v.ad_id): v for v in perf.variant_metrics}
            total = Decimal("0")
            for a in allocs:
                k = (a.scope_id, a.ad_variant_id)
                v = vmap.get(k)
                if v is not None:
                    total += _variant_efficiency_rate(v, fin_by_sa.get(k), objective) * a.allocation_usd
            return total
        if objective == "cost_per_outcome":
            tot_spend = sum((o.total_spend_usd for o in matched), Decimal("0"))
            tot_out = sum(o.total_qualifying_outcomes for o in matched)
            return (Decimal(tot_out) / tot_spend) if tot_spend > Decimal("0") else Decimal("0")
        return Decimal(sum(o.total_qualifying_outcomes for o in matched))

    vmap = {(v.scope_id, v.ad_id): v for v in perf.variant_metrics}
    fin_by_sa = {
        (ev.scope_id, ev.ad_id): ev
        for ev in perf.financial_evaluation.variant_evaluations
    }
    total_obj = Decimal("0")
    for a in allocs:
        k = (a.scope_id, a.ad_variant_id)
        v = vmap.get(k)
        if v is None:
            continue
        fin_ev = fin_by_sa.get(k)
        if (v.is_indivisible_block or pkg.instructions.is_reservation_alternative_mode) and fin_ev is not None:
            if objective == "net_value" and fin_ev.projected_net_value_usd is not None:
                total_obj += fin_ev.projected_net_value_usd
                continue
            if objective == "max_confirmed_outcomes" and fin_ev.projected_outcomes is not None:
                total_obj += Decimal(fin_ev.projected_outcomes)
                continue
        rate = _variant_efficiency_rate(v, fin_ev, objective)
        total_obj += rate * a.allocation_usd
    return total_obj
