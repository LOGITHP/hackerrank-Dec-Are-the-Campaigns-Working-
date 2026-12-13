"""Deterministic Google OR-Tools CP-SAT campaign allocation optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from ortools.sat.python import cp_model

from data_foundation.models import CaseEvidencePackage, FixedBookingOption
from data_foundation.normalizer import normalize_matching_text
from src.analytics import (
    PerformanceSummary,
    VariantFinancialEvaluation,
    VariantMetricSnapshot,
    analyze_ad_and_scope_performance,
)
from src.data.canonical_models import Allocation, CampaignRule


def to_cents(value: Decimal) -> int:
    """Convert a Decimal USD value to exact integer cents."""
    return int((value * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def cents_to_decimal(cents: int) -> Decimal:
    """Convert integer cents back to clean Decimal USD (whole dollar when exact)."""
    if cents % 100 == 0:
        return Decimal(cents // 100)
    return (Decimal(cents) / Decimal(100)).quantize(Decimal("0.01"))


def _compute_unit_cents(values: list[Decimal]) -> int:
    """Use 100-cent ($1) steps when all budgets/caps are whole dollars, else 1-cent steps."""
    if all(to_cents(v) % 100 == 0 for v in values):
        return 100
    return 1


def resolve_fixed_option_scope_id(
    market_label: str,
    pkg: CaseEvidencePackage,
) -> str | None:
    """Map a FixedBookingComponent market_label to an eligible scope_id."""
    target = normalize_matching_text(market_label) or market_label.strip().lower()
    for sc in pkg.eligible_scopes:
        if sc.eligible is False:
            continue
        candidates = [sc.norm_region, sc.raw_region, sc.country]
        for cand in candidates:
            if cand:
                norm_cand = normalize_matching_text(cand) or cand.strip().lower()
                if norm_cand == target:
                    return sc.scope_id
    return None


def is_variant_fundable(
    variant: VariantMetricSnapshot,
    fin_eval: VariantFinancialEvaluation | None,
    pkg: CaseEvidencePackage,
) -> tuple[bool, str | None]:
    """Check whether a (scope_id, ad_id) variant satisfies all deterministic funding gates."""
    if not variant.eligible_scope:
        return False, "ineligible_scope"
    if not variant.bookable:
        return False, f"not_bookable:{','.join(variant.non_bookable_reasons) or 'blocked'}"
    if variant.metrics_blocked_by_pooling or variant.poolability_status == "not_poolable":
        return False, "not_poolable"
    if variant.effective_max_spend_usd is None or variant.effective_max_spend_usd <= Decimal("0"):
        return False, "zero_effective_max_spend"
    if variant.remaining_capacity is not None and variant.remaining_capacity <= 0:
        return False, "zero_remaining_capacity"
    if variant.primary_status != "confirmed" or variant.primary_metric_value is None:
        return False, f"primary_status={variant.primary_status}"
    if variant.secondary_status != "confirmed" or variant.secondary_meets_limit is not True:
        return False, f"secondary_status={variant.secondary_status},meets={variant.secondary_meets_limit}"

    min_outcomes = pkg.instructions.min_confirmed_outcomes_required
    if min_outcomes is not None:
        if (
            variant.total_qualifying_outcomes is None
            or variant.total_qualifying_outcomes < min_outcomes
        ):
            return False, f"below_min_confirmed_outcomes({variant.total_qualifying_outcomes}<{min_outcomes})"

    if variant.total_spend_usd is None or variant.total_spend_usd <= Decimal("0"):
        return False, "non_positive_historical_spend"
    if variant.total_qualifying_outcomes is None or variant.total_qualifying_outcomes <= 0:
        if pkg.request.objective in {"cost_per_outcome", "max_confirmed_outcomes"}:
            return False, "non_positive_outcomes"

    if pkg.request.objective == "net_value":
        net_per_dollar = (
            fin_eval.observed_net_value_per_dollar
            if fin_eval is not None and fin_eval.observed_net_value_per_dollar is not None
            else variant.net_value_per_dollar
        )
        if net_per_dollar is None or net_per_dollar <= Decimal("0"):
            return False, "non_positive_net_value"
        if (variant.is_indivisible_block or pkg.instructions.is_reservation_alternative_mode) and fin_eval is not None:
            if fin_eval.projected_net_value_usd is None or fin_eval.projected_net_value_usd <= Decimal("0"):
                return False, "non_positive_projected_net_value"

    if variant.is_indivisible_block:
        if (
            variant.indivisible_block_price_usd is None
            or variant.indivisible_block_price_usd <= Decimal("0")
        ):
            return False, "missing_indivisible_block_price"
        if variant.indivisible_block_price_usd > pkg.request.budget_usd:
            return False, "indivisible_block_exceeds_budget"
        if variant.indivisible_block_price_usd > variant.effective_max_spend_usd:
            return False, "indivisible_block_exceeds_cap"

    return True, None


@dataclass(frozen=True)
class _CandidateSpec:
    variant: VariantMetricSnapshot
    fin_eval: VariantFinancialEvaluation | None
    max_spend_cents: int
    indivisible_cents: int | None
    reservation_cents: int | None
    rate_scaled: int
    projected_outcomes: int
    projected_net_cents: int


def _variant_efficiency_rate(
    variant: VariantMetricSnapshot,
    fin_eval: VariantFinancialEvaluation | None,
    objective: str,
) -> Decimal:
    """Return exact per-dollar objective rate for linear spend optimization."""
    spend = variant.total_spend_usd or Decimal("1")
    outcomes = Decimal(variant.total_qualifying_outcomes or 0)
    if objective == "net_value":
        if fin_eval is not None and fin_eval.observed_net_value_usd is not None and spend > Decimal("0"):
            return fin_eval.observed_net_value_usd / spend
        if variant.net_value_usd is not None and spend > Decimal("0"):
            return variant.net_value_usd / spend
        return variant.net_value_per_dollar or Decimal("0")
    return outcomes / spend


def _active_shared_cap_cents(
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
) -> tuple[set[str], int | None]:
    shared = performance.financial_evaluation.shared_cap_evaluation
    if (
        shared is not None
        and shared.effective_on_valid
        and shared.effective_cap_usd is not None
    ):
        return set(shared.ad_ids), to_cents(shared.effective_cap_usd)
    return set(), None


def _scope_caps_cents(pkg: CaseEvidencePackage) -> dict[str, int]:
    caps: dict[str, int] = {}
    for sc in pkg.eligible_scopes:
        if sc.eligible is not False and sc.effective_scope_cap_usd is not None:
            caps[sc.scope_id] = to_cents(sc.effective_scope_cap_usd)
    return caps


def _solve_fixed_booking_options(
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary,
) -> list[Allocation]:
    """Solve mutually-overlapping FixedBookingOptions via OR-Tools CP-SAT binary MILP."""
    options: list[FixedBookingOption] = list(pkg.instructions.fixed_booking_options)
    if not options:
        return []

    budget_cents = to_cents(pkg.request.budget_usd)
    if budget_cents <= 0:
        return []

    variant_map = {(v.scope_id, v.ad_id): v for v in performance.variant_metrics}
    scope_caps = _scope_caps_cents(pkg)
    shared_ad_ids, shared_cap_cents = _active_shared_cap_cents(pkg, performance)

    model = cp_model.CpModel()
    x_vars = [model.NewBoolVar(f"fixed_opt_{i}") for i in range(len(options))]
    name_to_idx = {opt.option_name: i for i, opt in enumerate(options)}

    # Resolve component scopes and force infeasible options to 0.
    resolved_components: list[list[tuple[str, str, int, str, int, int]]] = []
    for idx, opt in enumerate(options):
        comp_tuples: list[tuple[str, str, int, str, int, int]] = []
        valid_opt = True
        for comp in opt.components:
            sid = resolve_fixed_option_scope_id(comp.market_label, pkg)
            if sid is None:
                valid_opt = False
                break
            v = variant_map.get((sid, comp.ad_id))
            if v is not None and (not v.eligible_scope or not v.bookable or v.poolability_status == "not_poolable"):
                valid_opt = False
                break
            comp_tuples.append(
                (
                    sid,
                    comp.ad_id,
                    to_cents(comp.spend_usd),
                    normalize_matching_text(comp.market_label) or comp.market_label.lower(),
                    comp.installs,
                    comp.uninstalls,
                )
            )
        resolved_components.append(comp_tuples)
        if not valid_opt or to_cents(opt.total_spend_usd) > budget_cents:
            model.Add(x_vars[idx] == 0)

    # Mutual overlap exclusions.
    seen_pairs: set[tuple[int, int]] = set()
    for i, opt in enumerate(options):
        for other_name in opt.overlaps_with:
            j = name_to_idx.get(other_name)
            if j is not None and j != i:
                pair = (min(i, j), max(i, j))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    model.Add(x_vars[pair[0]] + x_vars[pair[1]] <= 1)

    # Global budget constraint.
    model.Add(
        sum(x_vars[i] * to_cents(opt.total_spend_usd) for i, opt in enumerate(options))
        <= budget_cents
    )

    # Per-variant cap, per-scope cap, and shared ad cap.
    by_sa: dict[tuple[str, str], list[tuple[int, int]]] = {}
    by_scope: dict[str, list[tuple[int, int]]] = {}
    shared_terms: list[tuple[int, int]] = []
    by_market_sec: dict[str, list[tuple[int, int, int]]] = {}

    for i, comps in enumerate(resolved_components):
        for sid, ad_id, spend_c, mkt, installs, uninstalls in comps:
            by_sa.setdefault((sid, ad_id), []).append((i, spend_c))
            by_scope.setdefault(sid, []).append((i, spend_c))
            if ad_id in shared_ad_ids:
                shared_terms.append((i, spend_c))
            by_market_sec.setdefault(mkt, []).append((i, installs, uninstalls))

    for (sid, ad_id), terms in by_sa.items():
        v = variant_map.get((sid, ad_id))
        if v is not None and v.effective_max_spend_usd is not None:
            model.Add(
                sum(x_vars[i] * sc for i, sc in terms) <= to_cents(v.effective_max_spend_usd)
            )

    for sid, terms in by_scope.items():
        if sid in scope_caps:
            model.Add(sum(x_vars[i] * sc for i, sc in terms) <= scope_caps[sid])

    if shared_cap_cents is not None and shared_terms:
        model.Add(sum(x_vars[i] * sc for i, sc in shared_terms) <= shared_cap_cents)

    # Combined secondary limit across selected options (exact rational cross-multiplication).
    limit_bp = int(
        (pkg.request.secondary_limit_pct * Decimal("100")).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )
    total_uninstalls_expr = sum(x_vars[i] * opt.total_uninstalls for i, opt in enumerate(options))
    total_installs_expr = sum(x_vars[i] * opt.total_installs for i, opt in enumerate(options))
    if pkg.request.secondary_operator == "<=":
        model.Add(10000 * total_uninstalls_expr <= limit_bp * total_installs_expr)
    else:
        model.Add(10000 * total_uninstalls_expr >= limit_bp * total_installs_expr)

    # Optional per-market secondary cap (e.g., case_442 12% uninstall cap per funded market).
    if pkg.instructions.per_market_secondary_cap_pct is not None:
        mkt_bp = int(
            (pkg.instructions.per_market_secondary_cap_pct * Decimal("100")).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
        for mkt_terms in by_market_sec.values():
            mkt_uninst = sum(x_vars[i] * uninst for i, _, uninst in mkt_terms)
            mkt_inst = sum(x_vars[i] * inst for i, inst, _ in mkt_terms)
            if pkg.request.secondary_operator == "<=":
                model.Add(10000 * mkt_uninst <= mkt_bp * mkt_inst)
            else:
                model.Add(10000 * mkt_uninst >= mkt_bp * mkt_inst)

    # Objective: maximize qualifying outcomes (tie-break: lower spend, deterministic index).
    obj_terms = []
    for i, opt in enumerate(options):
        spend_c = to_cents(opt.total_spend_usd)
        weight = opt.total_qualifying_outcomes * 1_000_000 - spend_c
        obj_terms.append(x_vars[i] * weight)
    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return []

    aggregated_cents: dict[tuple[str, str], int] = {}
    for i, comps in enumerate(resolved_components):
        if solver.Value(x_vars[i]) == 1:
            for sid, ad_id, spend_c, _, _, _ in comps:
                aggregated_cents[(sid, ad_id)] = aggregated_cents.get((sid, ad_id), 0) + spend_c

    return [
        Allocation(
            ad_variant_id=ad_id,
            scope_id=scope_id,
            allocation_usd=cents_to_decimal(cents),
        )
        for (scope_id, ad_id), cents in aggregated_cents.items()
        if cents > 0
    ]


def optimize_campaign_allocation(
    pkg: CaseEvidencePackage,
    performance: PerformanceSummary | None = None,
    *,
    campaign_rules: list[CampaignRule] | None = None,
) -> list[Allocation]:
    """Solve deterministic constrained campaign budget allocation using OR-Tools CP-SAT."""
    if performance is None:
        performance = analyze_ad_and_scope_performance(pkg, campaign_rules=campaign_rules)

    if pkg.request.budget_usd <= Decimal("0"):
        return []

    if pkg.instructions.fixed_booking_options:
        return _solve_fixed_booking_options(pkg, performance)

    fin_by_sa = {
        (ev.scope_id, ev.ad_id): ev
        for ev in performance.financial_evaluation.variant_evaluations
    }
    scope_caps = _scope_caps_cents(pkg)
    shared_ad_ids, shared_cap_cents = _active_shared_cap_cents(pkg, performance)
    budget_cents = to_cents(pkg.request.budget_usd)

    candidates: list[_CandidateSpec] = []
    is_res_mode = pkg.instructions.is_reservation_alternative_mode
    has_indivisible = any(v.is_indivisible_block for v in performance.variant_metrics)

    sorted_variants = sorted(performance.variant_metrics, key=lambda v: (v.scope_id, v.ad_id))
    for v in sorted_variants:
        fin_ev = fin_by_sa.get((v.scope_id, v.ad_id))
        fundable, _ = is_variant_fundable(v, fin_ev, pkg)
        if not fundable:
            continue

        assert v.effective_max_spend_usd is not None
        max_spend_c = to_cents(v.effective_max_spend_usd)
        indiv_c = (
            to_cents(v.indivisible_block_price_usd)
            if v.is_indivisible_block and v.indivisible_block_price_usd is not None
            else None
        )
        res_c: int | None = None
        if is_res_mode:
            quoted = (
                fin_ev.quoted_spend_usd
                if fin_ev is not None and fin_ev.quoted_spend_usd is not None
                else min(pkg.request.budget_usd, v.effective_max_spend_usd)
            )
            res_c = to_cents(quoted)
            if res_c <= 0 or res_c > budget_cents or res_c > max_spend_c:
                continue

        rate = _variant_efficiency_rate(v, fin_ev, pkg.request.objective)
        rate_scaled = int((rate * Decimal("1000000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        if rate_scaled <= 0:
            continue

        proj_out = fin_ev.projected_outcomes if (fin_ev and fin_ev.projected_outcomes is not None) else 0
        proj_net_c = (
            to_cents(fin_ev.projected_net_value_usd)
            if (fin_ev and fin_ev.projected_net_value_usd is not None)
            else 0
        )

        candidates.append(
            _CandidateSpec(
                variant=v,
                fin_eval=fin_ev,
                max_spend_cents=max_spend_c,
                indivisible_cents=indiv_c,
                reservation_cents=res_c,
                rate_scaled=rate_scaled,
                projected_outcomes=proj_out,
                projected_net_cents=proj_net_c,
            )
        )

    if not candidates:
        return []

    # Determine integer step granularity ($1 = 100 cents when all constraints are whole USD).
    cap_values: list[Decimal] = [pkg.request.budget_usd]
    for c in candidates:
        cap_values.append(c.variant.effective_max_spend_usd or Decimal("0"))
        if c.indivisible_cents is not None:
            cap_values.append(cents_to_decimal(c.indivisible_cents))
        if c.reservation_cents is not None:
            cap_values.append(cents_to_decimal(c.reservation_cents))
    for sc in pkg.eligible_scopes:
        if sc.effective_scope_cap_usd is not None:
            cap_values.append(sc.effective_scope_cap_usd)
    if shared_cap_cents is not None:
        cap_values.append(cents_to_decimal(shared_cap_cents))

    unit_cents = _compute_unit_cents(cap_values)
    budget_units = budget_cents // unit_cents

    model = cp_model.CpModel()
    spend_vars: list[cp_model.IntVar] = []
    mutually_exclusive_flags: list[cp_model.IntVar] = []
    obj_terms: list[cp_model.LinearExpr] = []

    n_cand = len(candidates)
    for idx, cand in enumerate(candidates):
        sid = cand.variant.scope_id
        ad_id = cand.variant.ad_id
        max_units = min(budget_units, cand.max_spend_cents // unit_cents)
        tie_bonus = n_cand - idx

        if cand.indivisible_cents is not None:
            block_units = cand.indivisible_cents // unit_cents
            b = model.NewBoolVar(f"block_{sid}_{ad_id}")
            s = model.NewIntVar(0, max_units, f"spend_{sid}_{ad_id}")
            model.Add(s == b * block_units)
            spend_vars.append(s)
            mutually_exclusive_flags.append(b)
            if pkg.request.objective == "net_value":
                obj_terms.append(b * (cand.projected_net_cents * 1_000 + tie_bonus))
            elif pkg.request.objective == "max_confirmed_outcomes":
                obj_terms.append(b * (cand.projected_outcomes * 1_000_000 + tie_bonus))
            else:
                obj_terms.append(s * (cand.rate_scaled * 1_000 + tie_bonus))
        elif is_res_mode and cand.reservation_cents is not None:
            res_units = cand.reservation_cents // unit_cents
            b = model.NewBoolVar(f"res_{sid}_{ad_id}")
            s = model.NewIntVar(0, max_units, f"spend_{sid}_{ad_id}")
            model.Add(s == b * res_units)
            spend_vars.append(s)
            mutually_exclusive_flags.append(b)
            if pkg.request.objective == "net_value":
                obj_terms.append(b * (cand.projected_net_cents * 1_000 + tie_bonus))
            elif pkg.request.objective == "max_confirmed_outcomes":
                obj_terms.append(b * (cand.projected_outcomes * 1_000_000 + tie_bonus))
            else:
                obj_terms.append(s * (cand.rate_scaled * 1_000 + tie_bonus))
        else:
            s = model.NewIntVar(0, max_units, f"spend_{sid}_{ad_id}")
            spend_vars.append(s)
            obj_terms.append(s * (cand.rate_scaled * 1_000 + tie_bonus))

    # Mutual exclusivity across indivisible blocks or reservation alternatives.
    if (is_res_mode or has_indivisible) and mutually_exclusive_flags:
        model.Add(sum(mutually_exclusive_flags) <= 1)

    # Global budget constraint.
    model.Add(sum(spend_vars) <= budget_units)

    # Per-scope cap constraints.
    by_scope: dict[str, list[cp_model.IntVar]] = {}
    shared_vars: list[cp_model.IntVar] = []
    for cand, svar in zip(candidates, spend_vars, strict=True):
        by_scope.setdefault(cand.variant.scope_id, []).append(svar)
        if cand.variant.ad_id in shared_ad_ids:
            shared_vars.append(svar)

    for sid, svars in by_scope.items():
        if sid in scope_caps:
            model.Add(sum(svars) <= scope_caps[sid] // unit_cents)

    # Shared multi-ad cap constraint (e.g., case_82).
    if shared_cap_cents is not None and shared_vars:
        model.Add(sum(shared_vars) <= shared_cap_cents // unit_cents)

    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return []

    allocations: list[Allocation] = []
    for cand, svar in zip(candidates, spend_vars, strict=True):
        units = solver.Value(svar)
        if units > 0:
            allocations.append(
                Allocation(
                    ad_variant_id=cand.variant.ad_id,
                    scope_id=cand.variant.scope_id,
                    allocation_usd=cents_to_decimal(units * unit_cents),
                )
            )
    # Sort descending by efficiency rate then scope/ad for clean deterministic output order.
    rate_lookup = {(c.variant.scope_id, c.variant.ad_id): c.rate_scaled for c in candidates}
    allocations.sort(
        key=lambda a: (
            -rate_lookup[(a.scope_id, a.ad_variant_id)],
            a.scope_id,
            a.ad_variant_id,
        )
    )
    return allocations
