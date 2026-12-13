"""Safe deterministic Decimal financial, cap, and test-schedule evaluator.

Never uses ``eval()`` or dynamic code execution. All formulas use explicit
``Decimal`` arithmetic for unit values, incentives, floor reservation rules,
indivisible blocks, shared ad caps, fixed media-plan bundles, and A/B test
budget/schedule feasibility.
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from data_foundation.models import (
    ActiveAdLimitRecord,
    CaseEvidencePackage,
    FixedBookingOption,
    QuestionInstructions,
    RequestRecord,
    SharedAdCapSpec,
    TestSlotSpec,
    VariantScopeSummary,
)
from data_foundation.normalizer import is_valid_iso_date, to_decimal
from data_foundation.question_extractor import parse_month_day_or_iso
from src.analytics.metric_calculator import (
    compute_cost_per_outcome,
    compute_net_value,
    compute_net_value_per_dollar,
    compute_secondary_rate_pct,
    evaluate_secondary_limit,
    floor_decimal_int,
    resolve_effective_unit_value_usd,
    round_decimal,
)
from src.data.canonical_models import CampaignRule


class VariantFinancialEvaluation(BaseModel):
    """Deterministic financial evaluation for one (scope_id, ad_id) variant."""

    model_config = ConfigDict(frozen=True)

    scope_id: str
    ad_id: str
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"] = "single_delivery"
    blocked_by_pooling: bool = False
    bookable: bool
    secondary_meets_limit: bool | None = None
    effective_max_spend_usd: Decimal
    historical_spend_usd: Decimal | None = None
    historical_outcomes: int | None = None
    unit_value_used_usd: Decimal | None = None
    incentive_cost_used_usd: Decimal | None = None
    net_unit_value_usd: Decimal | None = None
    observed_net_value_usd: Decimal | None = None
    observed_net_value_per_dollar: Decimal | None = None
    is_reservation_alternative: bool = False
    is_indivisible_block: bool = False
    indivisible_block_price_usd: Decimal | None = None
    quoted_spend_usd: Decimal | None = None
    fits_budget: bool = True
    projected_outcomes: int | None = None
    projected_net_value_usd: Decimal | None = None
    is_positive_net_value: bool | None = None
    notes: list[str] = Field(default_factory=list)


class SharedCapEvaluation(BaseModel):
    """Effective-date evaluation of a shared multi-ad spend cap (e.g., case_82)."""

    model_config = ConfigDict(frozen=True)

    ad_ids: list[str]
    effective_cap_usd: Decimal | None = None
    effective_on: str | None = None
    effective_on_valid: bool = True
    budget_usd: Decimal
    max_allocatable_under_shared_cap_usd: Decimal | None = None
    unallocated_due_to_shared_cap_usd: Decimal | None = None


class FixedBookingOptionEvaluation(BaseModel):
    """Deterministic evaluation of a fixed non-proratable media-plan bundle."""

    model_config = ConfigDict(frozen=True)

    option_name: str
    total_spend_usd: Decimal
    total_qualifying_outcomes: int
    total_installs: int
    total_uninstalls: int
    cost_per_outcome_usd: Decimal | None = None
    overall_secondary_rate_pct: Decimal | None = None
    all_components_meet_limit: bool
    fits_budget: bool
    overlaps_with: list[str] = Field(default_factory=list)
    feasible: bool


class TestSlotEvaluation(BaseModel):
    """Budget, recipient capacity, and delivery/review schedule check for a test slot."""

    model_config = ConfigDict(frozen=True)

    slot_name: str
    source_limit_id: str | None = None
    ad_id: str | None = None
    scope_id: str | None = None
    media_per_arm_usd: Decimal | None = None
    setup_fee_usd: Decimal | None = None
    total_test_cost_usd: Decimal | None = None
    available_for_test_usd: Decimal
    fits_budget: bool | None = None
    min_recipients_per_arm: int | None = None
    available_recipients_per_arm: int | None = None
    daily_assignments_per_arm: int | None = None
    delivery_days_needed: int | None = None
    review_days_after_delivery: int | None = None
    total_days_needed: int | None = None
    start_date_text: str | None = None
    expected_result_date: str | None = None
    result_deadline: str
    meets_recipient_capacity: bool | None = None
    fits_deadline: bool | None = None
    feasible: bool


class FinancialEvaluationResult(BaseModel):
    """Complete deterministic financial and schedule evaluation for a case."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    as_of: str
    decision_deadline: str
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    budget_usd: Decimal
    planned_rollout_spend_usd: Decimal
    available_for_test_usd: Decimal
    is_reservation_alternative_mode: bool = False
    has_indivisible_blocks: bool = False
    variant_evaluations: list[VariantFinancialEvaluation] = Field(default_factory=list)
    recommended_mutually_exclusive_winner: VariantFinancialEvaluation | None = None
    shared_cap_evaluation: SharedCapEvaluation | None = None
    fixed_option_evaluations: list[FixedBookingOptionEvaluation] = Field(default_factory=list)
    estimated_question_test_cost_usd: Decimal | None = None
    question_test_fits_budget: bool | None = None
    test_slot_evaluations: list[TestSlotEvaluation] = Field(default_factory=list)
    recommended_test_slot: TestSlotEvaluation | None = None
    applied_rule_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def compute_test_cost_usd(
    *,
    media_per_arm_usd: Decimal | None,
    setup_fee_usd: Decimal | None = None,
    explicit_total_cost_usd: Decimal | None = None,
) -> Decimal | None:
    """Compute exact 2-arm test cost = 2 * media_per_arm + setup_fee, or explicit total."""
    if media_per_arm_usd is not None:
        return round_decimal(media_per_arm_usd * Decimal("2") + (setup_fee_usd or Decimal("0")))
    if explicit_total_cost_usd is not None:
        return round_decimal(explicit_total_cost_usd)
    return None


def _evaluate_test_slot(
    slot: TestSlotSpec,
    *,
    available_for_test_usd: Decimal,
    result_deadline: str,
) -> TestSlotEvaluation:
    total_cost = compute_test_cost_usd(
        media_per_arm_usd=slot.media_per_arm_usd,
        setup_fee_usd=slot.setup_fee_usd,
        explicit_total_cost_usd=slot.total_test_cost_usd,
    )
    fits_budget = (total_cost <= available_for_test_usd) if total_cost is not None else None

    deliv_days = slot.delivery_days_needed
    if deliv_days is None and slot.min_recipients_per_arm is not None and slot.daily_assignments_per_arm:
        deliv_days = math.ceil(slot.min_recipients_per_arm / slot.daily_assignments_per_arm)

    total_days = slot.total_days_needed
    if total_days is None and deliv_days is not None and slot.review_days_after_delivery is not None:
        total_days = deliv_days + slot.review_days_after_delivery

    exp_date = slot.expected_result_date
    if exp_date is None and slot.start_date_text is not None and total_days is not None:
        exp_date = (date.fromisoformat(slot.start_date_text) + timedelta(days=total_days)).isoformat()

    meets_cap = slot.meets_recipient_capacity
    if (
        meets_cap is None
        and slot.available_recipients_per_arm is not None
        and slot.min_recipients_per_arm is not None
    ):
        meets_cap = slot.available_recipients_per_arm >= slot.min_recipients_per_arm

    fits_ddl = (exp_date <= result_deadline) if exp_date is not None else slot.fits_deadline
    has_budget_dim = total_cost is not None
    has_cap_dim = (
        slot.min_recipients_per_arm is not None
        or slot.available_recipients_per_arm is not None
        or slot.meets_recipient_capacity is not None
    )
    has_ddl_dim = (
        exp_date is not None
        or slot.fits_deadline is not None
        or slot.start_date_text is not None
        or total_days is not None
    )
    budget_ok = (fits_budget is True) if has_budget_dim else True
    cap_ok = (meets_cap is True) if has_cap_dim else True
    ddl_ok = (fits_ddl is True) if has_ddl_dim else True
    feasible = (
        (has_budget_dim or has_cap_dim or has_ddl_dim)
        and budget_ok
        and cap_ok
        and ddl_ok
    )

    return TestSlotEvaluation(
        slot_name=slot.slot_name,
        source_limit_id=slot.source_limit_id,
        ad_id=slot.ad_id,
        scope_id=slot.scope_id,
        media_per_arm_usd=slot.media_per_arm_usd,
        setup_fee_usd=slot.setup_fee_usd,
        total_test_cost_usd=total_cost,
        available_for_test_usd=available_for_test_usd,
        fits_budget=fits_budget,
        min_recipients_per_arm=slot.min_recipients_per_arm,
        available_recipients_per_arm=slot.available_recipients_per_arm,
        daily_assignments_per_arm=slot.daily_assignments_per_arm,
        delivery_days_needed=deliv_days,
        review_days_after_delivery=slot.review_days_after_delivery,
        total_days_needed=total_days,
        start_date_text=slot.start_date_text,
        expected_result_date=exp_date,
        result_deadline=result_deadline,
        meets_recipient_capacity=meets_cap,
        fits_deadline=fits_ddl,
        feasible=feasible,
    )


def _evaluate_shared_cap(
    instructions: QuestionInstructions,
    request: RequestRecord,
) -> tuple[SharedCapEvaluation | None, list[str]]:
    cap_spec = instructions.shared_ad_cap
    if cap_spec is None:
        return None, []
    warnings: list[str] = []

    eligible_dated = [
        c
        for c in cap_spec.dated_caps
        if is_valid_iso_date(c.get("effective_on")) and str(c["effective_on"]) <= request.as_of
    ]
    eligible_dated.sort(key=lambda c: str(c["effective_on"]))
    if eligible_dated:
        eff_on = str(eligible_dated[-1]["effective_on"])
        eff_cap = to_decimal(eligible_dated[-1].get("cap_usd"), field_name="dated_cap_usd")
        eff_valid = True
    else:
        eff_on = cap_spec.effective_on
        eff_cap = cap_spec.effective_cap_usd
        eff_valid = (eff_on is None or eff_on <= request.as_of) and (
            not cap_spec.dated_caps
            or any(is_valid_iso_date(c.get("effective_on")) for c in cap_spec.dated_caps)
        )
        if not eff_valid:
            warnings.append(
                f"Shared ad cap effective_on={eff_on} > as_of={request.as_of} or missing valid date; cap excluded."
            )
            eff_cap = None

    max_alloc = min(request.budget_usd, eff_cap) if eff_cap is not None else request.budget_usd
    unalloc_gap = (request.budget_usd - max_alloc) if eff_cap is not None else Decimal("0")

    return (
        SharedCapEvaluation(
            ad_ids=list(cap_spec.ad_ids),
            effective_cap_usd=eff_cap,
            effective_on=eff_on,
            effective_on_valid=eff_valid,
            budget_usd=request.budget_usd,
            max_allocatable_under_shared_cap_usd=max_alloc,
            unallocated_due_to_shared_cap_usd=unalloc_gap,
        ),
        warnings,
    )


def _evaluate_fixed_option(
    option: FixedBookingOption,
    *,
    request: RequestRecord,
    per_market_cap_pct: Decimal | None,
) -> FixedBookingOptionEvaluation:
    cpo = compute_cost_per_outcome(option.total_spend_usd, option.total_qualifying_outcomes)
    overall_sec = compute_secondary_rate_pct(option.total_uninstalls, option.total_installs)
    cap_limit = per_market_cap_pct if per_market_cap_pct is not None else request.secondary_limit_pct

    comp_ok = True
    if option.components:
        for comp in option.components:
            comp_rate = compute_secondary_rate_pct(comp.uninstalls, comp.installs)
            meets = evaluate_secondary_limit(comp_rate, request.secondary_operator, cap_limit)
            if meets is not True:
                comp_ok = False
                break
    else:
        meets_overall = evaluate_secondary_limit(
            overall_sec, request.secondary_operator, cap_limit
        )
        comp_ok = meets_overall is True

    fits_budget = option.total_spend_usd <= request.budget_usd
    return FixedBookingOptionEvaluation(
        option_name=option.option_name,
        total_spend_usd=option.total_spend_usd,
        total_qualifying_outcomes=option.total_qualifying_outcomes,
        total_installs=option.total_installs,
        total_uninstalls=option.total_uninstalls,
        cost_per_outcome_usd=cpo,
        overall_secondary_rate_pct=overall_sec,
        all_components_meet_limit=comp_ok,
        fits_budget=fits_budget,
        overlaps_with=list(option.overlaps_with),
        feasible=(fits_budget and comp_ok),
    )


def _project_floor_outcomes_and_net_value(
    *,
    quoted_spend: Decimal | None,
    historical_outcomes: int | None,
    historical_spend: Decimal | None,
    net_unit_value: Decimal | None,
) -> tuple[int | None, Decimal | None, bool | None]:
    """Shared deterministic floor projection for reservation and indivisible block quotes."""
    if (
        quoted_spend is None
        or quoted_spend <= Decimal("0")
        or historical_outcomes is None
        or historical_spend is None
        or historical_spend <= Decimal("0")
    ):
        return None, None, None

    raw_proj = (quoted_spend * Decimal(historical_outcomes)) / historical_spend
    proj_outcomes = floor_decimal_int(raw_proj)
    proj_net: Decimal | None = None
    is_pos_net: bool | None = None
    if net_unit_value is not None:
        proj_net = round_decimal(Decimal(proj_outcomes) * net_unit_value - quoted_spend)
        is_pos_net = proj_net > Decimal("0")
    return proj_outcomes, proj_net, is_pos_net


def _evaluate_variant(
    v: VariantScopeSummary,
    *,
    request: RequestRecord,
    instructions: QuestionInstructions,
    active_limits: list[ActiveAdLimitRecord] | None = None,
) -> tuple[VariantFinancialEvaluation, list[str]]:
    notes: list[str] = []
    warnings: list[str] = []

    if v.poolability_status == "not_poolable":
        msg = (
            f"({v.scope_id}, {v.ad_id}) blocked from financial evaluation: "
            f"poolability_status='not_poolable' ({v.pooling_reason or 'confounded deliveries'})."
        )
        warnings.append(msg)
        notes.append(msg)
        return (
            VariantFinancialEvaluation(
                scope_id=v.scope_id,
                ad_id=v.ad_id,
                poolability_status=v.poolability_status,
                blocked_by_pooling=True,
                bookable=v.bookable,
                secondary_meets_limit=v.secondary_meets_limit,
                effective_max_spend_usd=v.effective_max_spend_usd,
                is_reservation_alternative=instructions.is_reservation_alternative_mode,
                is_indivisible_block=v.is_indivisible_block,
                indivisible_block_price_usd=v.indivisible_block_price_usd,
                fits_budget=False,
                notes=notes,
            ),
            warnings,
        )

    unit_val, unit_warn = resolve_effective_unit_value_usd(
        ad_id=v.ad_id,
        request=request,
        instructions=instructions,
        active_limits=active_limits,
    )
    if unit_warn:
        warnings.append(unit_warn)
        notes.append(unit_warn)

    inc_cost = request.incentive_cost_usd
    net_unit = (unit_val - (inc_cost or Decimal("0"))) if unit_val is not None else None

    obs_net: Decimal | None = None
    obs_net_per_dollar: Decimal | None = None
    if (
        v.total_qualifying_outcomes is not None
        and v.total_spend_usd is not None
        and unit_val is not None
    ):
        obs_net = compute_net_value(
            v.total_qualifying_outcomes, unit_val, v.total_spend_usd, inc_cost
        )
        obs_net_per_dollar = compute_net_value_per_dollar(obs_net, v.total_spend_usd)

    is_res = instructions.is_reservation_alternative_mode
    is_indiv = v.is_indivisible_block
    quoted_spend: Decimal | None = None
    fits_budget = True
    proj_outcomes: int | None = None
    proj_net: Decimal | None = None
    is_pos_net: bool | None = None

    if is_indiv and v.indivisible_block_price_usd is not None:
        quoted_spend = v.indivisible_block_price_usd
        fits_budget = quoted_spend <= request.budget_usd and v.effective_max_spend_usd >= quoted_spend
        proj_outcomes, proj_net, is_pos_net = _project_floor_outcomes_and_net_value(
            quoted_spend=quoted_spend,
            historical_outcomes=v.total_qualifying_outcomes,
            historical_spend=v.total_spend_usd,
            net_unit_value=net_unit,
        )
        notes.append(f"Indivisible block price=${quoted_spend}, fits_budget={fits_budget}.")
    elif is_res:
        quoted_spend = min(request.budget_usd, v.effective_max_spend_usd)
        fits_budget = quoted_spend > Decimal("0") and quoted_spend <= request.budget_usd
        proj_outcomes, proj_net, is_pos_net = _project_floor_outcomes_and_net_value(
            quoted_spend=quoted_spend,
            historical_outcomes=v.total_qualifying_outcomes,
            historical_spend=v.total_spend_usd,
            net_unit_value=net_unit,
        )
        notes.append(
            f"Reservation alternative price=${quoted_spend}, floor_outcomes={proj_outcomes}, "
            f"projected_net_value=${proj_net}."
        )

    return (
        VariantFinancialEvaluation(
            scope_id=v.scope_id,
            ad_id=v.ad_id,
            poolability_status=v.poolability_status,
            blocked_by_pooling=False,
            bookable=v.bookable,
            secondary_meets_limit=v.secondary_meets_limit,
            effective_max_spend_usd=v.effective_max_spend_usd,
            historical_spend_usd=v.total_spend_usd,
            historical_outcomes=v.total_qualifying_outcomes,
            unit_value_used_usd=unit_val,
            incentive_cost_used_usd=inc_cost,
            net_unit_value_usd=net_unit,
            observed_net_value_usd=obs_net,
            observed_net_value_per_dollar=obs_net_per_dollar,
            is_reservation_alternative=is_res,
            is_indivisible_block=is_indiv,
            indivisible_block_price_usd=v.indivisible_block_price_usd,
            quoted_spend_usd=quoted_spend,
            fits_budget=fits_budget,
            projected_outcomes=proj_outcomes,
            projected_net_value_usd=proj_net,
            is_positive_net_value=is_pos_net,
            notes=notes,
        ),
        warnings,
    )


def _select_mutually_exclusive_winner(
    evals: list[VariantFinancialEvaluation],
    *,
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"],
    is_reservation_mode: bool,
) -> VariantFinancialEvaluation | None:
    eligible = [
        e
        for e in evals
        if e.bookable
        and not e.blocked_by_pooling
        and e.poolability_status != "not_poolable"
        and e.secondary_meets_limit is True
        and e.fits_budget
        and (e.is_reservation_alternative or e.is_indivisible_block)
    ]
    if is_reservation_mode:
        eligible = [e for e in eligible if e.projected_net_value_usd is not None and e.projected_net_value_usd > Decimal("0")]

    if not eligible:
        return None

    if objective == "net_value":
        valid = [e for e in eligible if e.projected_net_value_usd is not None]
        if not valid:
            return None
        valid.sort(key=lambda e: (-e.projected_net_value_usd, e.scope_id, e.ad_id))  # type: ignore[operator]
        return valid[0]

    if objective == "max_confirmed_outcomes":
        valid = [e for e in eligible if e.projected_outcomes is not None]
        if not valid:
            return None
        valid.sort(key=lambda e: (-e.projected_outcomes, e.scope_id, e.ad_id))  # type: ignore[operator]
        return valid[0]

    # cost_per_outcome fallback
    valid = [
        e
        for e in eligible
        if e.projected_outcomes is not None and e.projected_outcomes > 0 and e.quoted_spend_usd is not None
    ]
    if not valid:
        return None
    valid.sort(
        key=lambda e: (
            e.quoted_spend_usd / Decimal(e.projected_outcomes),  # type: ignore[operator]
            e.scope_id,
            e.ad_id,
        )
    )
    return valid[0]


_ABBREV_MONTHS = {
    "jan": "January",
    "feb": "February",
    "mar": "March",
    "apr": "April",
    "may": "May",
    "jun": "June",
    "jul": "July",
    "aug": "August",
    "sep": "September",
    "sept": "September",
    "oct": "October",
    "nov": "November",
    "dec": "December",
}

_DDL_PATTERN = re.compile(
    r"(?:report|settle|result|readout|results?)\s+(?:by|before)\s+(?:the\s+)?"
    r"((?:\d{4}-\d{2}-\d{2})|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sept(?:ember)?|Sep|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2})",
    re.I,
)


def _resolve_test_result_deadline(request: RequestRecord) -> str:
    ddl_m = _DDL_PATTERN.search(request.norm_question)
    if ddl_m:
        raw_tok = ddl_m.group(1).replace(".", "")
        parts = raw_tok.split()
        if len(parts) == 2 and parts[0].lower() in _ABBREV_MONTHS:
            raw_tok = f"{_ABBREV_MONTHS[parts[0].lower()]} {parts[1]}"
        parsed = parse_month_day_or_iso(raw_tok, reference_as_of=request.as_of)
        if parsed is not None:
            return parsed
    return request.decision_deadline


def _first_non_none(*values: object) -> object:
    for val in values:
        if val is not None:
            return val
    return None


def _reconcile_campaign_rules(
    *,
    request: RequestRecord,
    instructions: QuestionInstructions,
    campaign_rules: list[CampaignRule] | None,
) -> tuple[RequestRecord, QuestionInstructions, list[str], set[str], list[str]]:
    """Apply and reconcile structured CampaignRule constraints under as_of cutoff guards."""
    if not campaign_rules:
        return request, instructions, [], set(), []

    warnings: list[str] = []
    applied_ids: list[str] = []
    overridden_contrib_ads: set[str] = set()
    per_ad = dict(instructions.per_ad_unit_value_usd)
    signed_contrib = dict(instructions.signed_contribution_per_order_usd)
    shared_cap = instructions.shared_ad_cap
    is_res_mode = instructions.is_reservation_alternative_mode
    rounding_rule = instructions.reservation_rounding_rule
    min_outcomes = instructions.min_confirmed_outcomes_required
    test_media = instructions.test_media_per_arm_usd
    test_setup = instructions.test_setup_fee_usd
    est_test_cost = instructions.estimated_test_cost_usd
    inc_cost = request.incentive_cost_usd

    for rule in campaign_rules:
        if rule.reported_on is not None and rule.reported_on > request.as_of:
            warnings.append(
                f"CampaignRule {rule.rule_id} excluded: reported_on={rule.reported_on} > as_of={request.as_of}."
            )
            continue
        if rule.effective_on is not None and rule.effective_on > request.as_of:
            warnings.append(
                f"CampaignRule {rule.rule_id} excluded: effective_on={rule.effective_on} > as_of={request.as_of}."
            )
            continue

        params = rule.parameters if rule.parameters is not None else {}
        applied = False

        if rule.rule_type in {"financial_formula", "ad_limit"}:
            ad_id = params.get("ad_id")
            raw_unit = _first_non_none(
                params.get("per_ad_unit_value_usd"),
                params.get("unit_value_usd"),
                params.get("value_usd"),
            )
            if isinstance(ad_id, str) and raw_unit is not None:
                val = to_decimal(raw_unit, field_name=f"{rule.rule_id}.unit_value")
                if val is not None:
                    if ad_id in per_ad and per_ad[ad_id] != val:
                        warnings.append(
                            f"CampaignRule {rule.rule_id} overrides per_ad_unit_value_usd[{ad_id}] "
                            f"({per_ad[ad_id]} -> {val})."
                        )
                    per_ad[ad_id] = val
                    applied = True

            raw_contrib = params.get("signed_contribution_per_order_usd")
            if isinstance(ad_id, str) and raw_contrib is not None:
                c_val = to_decimal(raw_contrib, field_name=f"{rule.rule_id}.signed_contribution")
                if c_val is not None:
                    if ad_id in signed_contrib and signed_contrib[ad_id] != c_val:
                        warnings.append(
                            f"CampaignRule {rule.rule_id} overrides signed_contribution_per_order_usd[{ad_id}] "
                            f"({signed_contrib[ad_id]} -> {c_val})."
                        )
                    signed_contrib[ad_id] = c_val
                    overridden_contrib_ads.add(ad_id)
                    applied = True

            if params.get("incentive_cost_usd") is not None:
                rule_inc = to_decimal(params["incentive_cost_usd"], field_name=f"{rule.rule_id}.incentive_cost")
                if rule_inc is not None:
                    if inc_cost is not None and inc_cost != rule_inc:
                        warnings.append(
                            f"CampaignRule {rule.rule_id} overrides incentive_cost_usd ({inc_cost} -> {rule_inc})."
                        )
                    inc_cost = rule_inc
                    applied = True

            if "is_reservation_alternative_mode" in params:
                is_res_mode = bool(params["is_reservation_alternative_mode"])
                applied = True
            if params.get("reservation_rounding_rule") == "floor":
                rounding_rule = "floor"
                applied = True

        elif rule.rule_type == "shared_cap":
            raw_cap = _first_non_none(params.get("effective_cap_usd"), params.get("cap_usd"))
            ad_ids = [str(x) for x in params.get("ad_ids", [])]
            cap_dec = to_decimal(raw_cap, field_name=f"{rule.rule_id}.shared_cap") if raw_cap is not None else None
            if cap_dec is not None and ad_ids:
                if shared_cap is not None and shared_cap.effective_cap_usd != cap_dec:
                    warnings.append(
                        f"CampaignRule {rule.rule_id} reconciles shared_ad_cap "
                        f"({shared_cap.effective_cap_usd} -> {cap_dec})."
                    )
                shared_cap = SharedAdCapSpec(
                    ad_ids=ad_ids,
                    effective_cap_usd=cap_dec,
                    effective_on=rule.effective_on,
                    dated_caps=(
                        [{"effective_on": rule.effective_on, "cap_usd": str(cap_dec)}]
                        if rule.effective_on is not None
                        else []
                    ),
                )
                applied = True

        elif rule.rule_type == "objective":
            if params.get("min_confirmed_outcomes_required") is not None:
                min_outcomes = int(params["min_confirmed_outcomes_required"])
                applied = True

        elif rule.rule_type == "test_slot":
            if params.get("media_per_arm_usd") is not None:
                test_media = to_decimal(params["media_per_arm_usd"], field_name=f"{rule.rule_id}.media_per_arm")
                applied = True
            if params.get("setup_fee_usd") is not None:
                test_setup = to_decimal(params["setup_fee_usd"], field_name=f"{rule.rule_id}.setup_fee")
                applied = True
            if params.get("total_test_cost_usd") is not None:
                est_test_cost = to_decimal(params["total_test_cost_usd"], field_name=f"{rule.rule_id}.total_cost")
                applied = True

        if applied:
            applied_ids.append(rule.rule_id)

    updated_request = (
        request.model_copy(update={"incentive_cost_usd": inc_cost})
        if inc_cost != request.incentive_cost_usd
        else request
    )
    updated_instructions = instructions.model_copy(
        update={
            "per_ad_unit_value_usd": per_ad,
            "signed_contribution_per_order_usd": signed_contrib,
            "shared_ad_cap": shared_cap,
            "is_reservation_alternative_mode": is_res_mode,
            "reservation_rounding_rule": rounding_rule,
            "min_confirmed_outcomes_required": min_outcomes,
            "test_media_per_arm_usd": test_media,
            "test_setup_fee_usd": test_setup,
            "estimated_test_cost_usd": est_test_cost,
        }
    )
    return updated_request, updated_instructions, applied_ids, overridden_contrib_ads, warnings


def evaluate_campaign_financials(
    pkg: CaseEvidencePackage,
    *,
    planned_rollout_spend_usd: Decimal | None = None,
    campaign_rules: list[CampaignRule] | None = None,
    result_deadline: str | None = None,
) -> FinancialEvaluationResult:
    """Deterministically evaluate unit values, reservations, indivisible blocks, caps, and test schedules."""
    warnings: list[str] = []
    request, instructions, applied_rule_ids, overridden_contrib_ads, rule_warnings = _reconcile_campaign_rules(
        request=pkg.request,
        instructions=pkg.instructions,
        campaign_rules=campaign_rules,
    )
    warnings.extend(rule_warnings)

    limits_by_ad: dict[str, list[ActiveAdLimitRecord]] = {}
    for d in pkg.deliveries:
        for lim in (d.active_ad_limit, *d.upcoming_ad_limits):
            if lim is not None:
                if lim.ad_id in overridden_contrib_ads and lim.ad_id in instructions.signed_contribution_per_order_usd:
                    reconciled_val = instructions.signed_contribution_per_order_usd[lim.ad_id]
                    if lim.is_effective_at_cutoff and lim.effective_on <= request.as_of and lim.reported_on <= request.as_of:
                        lim = lim.model_copy(update={"signed_contribution_per_order_usd": reconciled_val})
                    else:
                        continue
                limits_by_ad.setdefault(lim.ad_id, []).append(lim)

    variant_evals: list[VariantFinancialEvaluation] = []
    for v in pkg.variant_scope_summaries:
        ev, ev_warns = _evaluate_variant(
            v,
            request=request,
            instructions=instructions,
            active_limits=limits_by_ad.get(v.ad_id),
        )
        variant_evals.append(ev)
        warnings.extend(ev_warns)

    has_indivisible = any(v.is_indivisible_block for v in pkg.variant_scope_summaries)
    winner: VariantFinancialEvaluation | None = None
    if instructions.is_reservation_alternative_mode or has_indivisible:
        winner = _select_mutually_exclusive_winner(
            variant_evals,
            objective=request.objective,
            is_reservation_mode=instructions.is_reservation_alternative_mode,
        )

    shared_cap_eval, cap_warns = _evaluate_shared_cap(instructions, request)
    warnings.extend(cap_warns)

    fixed_evals = [
        _evaluate_fixed_option(
            opt,
            request=request,
            per_market_cap_pct=instructions.per_market_secondary_cap_pct,
        )
        for opt in instructions.fixed_booking_options
    ]

    rollout_spend = planned_rollout_spend_usd if planned_rollout_spend_usd is not None else Decimal("0")
    available_for_test = max(Decimal("0"), request.budget_usd - rollout_spend)

    question_test_cost = compute_test_cost_usd(
        media_per_arm_usd=instructions.test_media_per_arm_usd,
        setup_fee_usd=instructions.test_setup_fee_usd,
        explicit_total_cost_usd=instructions.estimated_test_cost_usd,
    )
    question_fits_budget = (
        (question_test_cost <= available_for_test) if question_test_cost is not None else None
    )

    deadline = result_deadline or _resolve_test_result_deadline(request)
    slot_evals = [
        _evaluate_test_slot(
            slot,
            available_for_test_usd=available_for_test,
            result_deadline=deadline,
        )
        for slot in instructions.test_slot_specs
    ]

    feasible_slots = [s for s in slot_evals if s.feasible]
    recommended_slot: TestSlotEvaluation | None = None
    if feasible_slots:
        feasible_slots.sort(
            key=lambda s: (
                -(s.available_recipients_per_arm or 0),
                -(s.min_recipients_per_arm or 0),
                s.total_test_cost_usd if s.total_test_cost_usd is not None else Decimal("999999"),
                s.slot_name,
            )
        )
        recommended_slot = feasible_slots[0]

    return FinancialEvaluationResult(
        case_id=pkg.case_id,
        as_of=pkg.as_of,
        decision_deadline=request.decision_deadline,
        objective=request.objective,
        budget_usd=request.budget_usd,
        planned_rollout_spend_usd=rollout_spend,
        available_for_test_usd=available_for_test,
        is_reservation_alternative_mode=instructions.is_reservation_alternative_mode,
        has_indivisible_blocks=has_indivisible,
        variant_evaluations=variant_evals,
        recommended_mutually_exclusive_winner=winner,
        shared_cap_evaluation=shared_cap_eval,
        fixed_option_evaluations=fixed_evals,
        estimated_question_test_cost_usd=question_test_cost,
        question_test_fits_budget=question_fits_budget,
        test_slot_evaluations=slot_evals,
        recommended_test_slot=recommended_slot,
        applied_rule_ids=applied_rule_ids,
        warnings=warnings,
    )
