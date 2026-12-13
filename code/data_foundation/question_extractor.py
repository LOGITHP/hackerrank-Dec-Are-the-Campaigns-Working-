"""Deterministic instruction & finance-term extractor for questions and ad_limits.reason."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from decimal import Decimal
from typing import Iterable

from .models import (
    ActiveAdLimitRecord,
    AuditEvent,
    FixedBookingComponent,
    FixedBookingOption,
    QuestionInstructions,
    SharedAdCapSpec,
    TestSlotSpec,
)
from .normalizer import normalize_matching_text, to_decimal

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def parse_month_day_or_iso(text: str, *, reference_as_of: str) -> str | None:
    """Parse 'YYYY-MM-DD' or 'Month DD' using the reference year from as_of."""
    cleaned = normalize_matching_text(text) or ""
    iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", cleaned)
    if iso_m:
        return iso_m.group(1)
    md_m = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
        cleaned,
        re.I,
    )
    if md_m:
        year = int(reference_as_of[:4])
        month = _MONTHS[md_m.group(1).lower()]
        day = int(md_m.group(2))
        return date(year, month, day).isoformat()
    return None


def _parse_word_or_int(token: str) -> int:
    low = token.strip().lower()
    if low in _NUMBER_WORDS:
        return _NUMBER_WORDS[low]
    return int(low)


def parse_ad_limit_reason_economics(norm_reason: str) -> dict[str, object]:
    """Extract indivisible block pricing and signed contribution terms from ad_limits.reason."""
    low = norm_reason.lower()
    is_indivisible = (
        "signed indivisible booking" in low
        or "no partial placement" in low
        or "full block price" in low
    )
    indivisible_price: Decimal | None = None
    if is_indivisible:
        m = re.search(r"\$([0-9]+(?:\.[0-9]+)?)\s+total", norm_reason, re.I)
        if m:
            indivisible_price = to_decimal(m.group(1), field_name="indivisible_block_price")

    signed_contrib: Decimal | None = None
    m_contrib = re.search(
        r"contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying (?:order|unit)",
        norm_reason,
        re.I,
    )
    if m_contrib:
        signed_contrib = to_decimal(m_contrib.group(1), field_name="signed_contribution_per_order")

    return {
        "is_indivisible_block": is_indivisible,
        "indivisible_block_price_usd": indivisible_price,
        "signed_contribution_per_order_usd": signed_contrib,
    }


def _extract_test_slots_from_limit(
    limit: ActiveAdLimitRecord,
    *,
    as_of: str,
    result_deadline: str,
) -> list[TestSlotSpec]:
    """Extract single or dual (Standard/Accelerated) test-slot feasibility specs."""
    reason = limit.norm_reason
    low = reason.lower()
    slots: list[TestSlotSpec] = []

    # Shared start date & review days if specified
    start_m = re.search(
        r"(?:test slot is|begins|start)\s+((?:\d{4}-\d{2}-\d{2})|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})",
        reason,
        re.I,
    )
    start_iso = parse_month_day_or_iso(start_m.group(1), reference_as_of=as_of) if start_m else None

    rev_m = re.search(
        r"allow\s+(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:more\s+)?days?\s+after delivery",
        low,
    )
    review_days = _parse_word_or_int(rev_m.group(1)) if rev_m else None

    # Pattern A: Dual mutually exclusive slots ("Standard costs $28 total... Accelerated costs $22 total...")
    dual_pattern = re.compile(
        r"(Standard|Accelerated)\s+costs\s+\$([0-9]+(?:\.[0-9]+)?)\s+total,\s*"
        r"needs\s+(\d+)\s+(?:assigned\s+users\s+)?per\s+arm,\s*"
        r"(?:has\s+(\d+)\s+available\s+per\s+arm\s+in\s+total,\s*and\s+delivers\s+(\d+)\s+per\s+arm\s+per\s+day|"
        r"can\s+deliver\s+(\d+)\s+per\s+arm\s+per\s+day,\s*and\s+has\s+(\d+)\s+approved\s+unique\s+users\s+per\s+arm\s+in\s+total)",
        re.I,
    )
    dual_matches = list(dual_pattern.finditer(reason))
    if dual_matches:
        for m in dual_matches:
            slot_name = m.group(1).capitalize()
            total_cost = to_decimal(m.group(2), field_name="slot_total_cost")
            min_rec = int(m.group(3))
            if m.group(4) is not None:
                avail_rec = int(m.group(4))
                daily_rec = int(m.group(5))
            else:
                daily_rec = int(m.group(6))
                avail_rec = int(m.group(7))
            deliv_days = math.ceil(min_rec / daily_rec) if daily_rec > 0 else None
            total_days = (deliv_days + review_days) if (deliv_days is not None and review_days is not None) else None
            exp_date = (
                (date.fromisoformat(start_iso) + timedelta(days=total_days)).isoformat()
                if (start_iso and total_days is not None)
                else None
            )
            slots.append(
                TestSlotSpec(
                    slot_name=slot_name,
                    source_limit_id=limit.limit_id,
                    ad_id=limit.ad_id,
                    scope_id=limit.scope_id,
                    start_date_text=start_iso,
                    total_test_cost_usd=total_cost,
                    min_recipients_per_arm=min_rec,
                    available_recipients_per_arm=avail_rec,
                    daily_assignments_per_arm=daily_rec,
                    review_days_after_delivery=review_days,
                    delivery_days_needed=deliv_days,
                    total_days_needed=total_days,
                    expected_result_date=exp_date,
                    meets_recipient_capacity=(avail_rec >= min_rec),
                    fits_deadline=(exp_date <= result_deadline) if exp_date else None,
                )
            )
        return slots

    # Pattern B: Single slot ("agreed media floor is $22 for each arm and the experiment readout setup is $6 once..." or "Media is $23 per arm with no setup charge...")
    if "each arm" in low or "per arm" in low:
        media_m = re.search(
            r"(?:media floor is|media is)\s+\$([0-9]+(?:\.[0-9]+)?)\s+(?:for each arm|per arm)",
            reason,
            re.I,
        )
        setup_m = re.search(r"setup is \$([0-9]+(?:\.[0-9]+)?)\s+once", reason, re.I)
        no_setup = "no setup charge" in low
        media_per_arm = to_decimal(media_m.group(1), field_name="slot_media_per_arm") if media_m else None
        setup_fee = Decimal("0") if no_setup else (to_decimal(setup_m.group(1), field_name="slot_setup_fee") if setup_m else Decimal("0"))
        total_cost = (media_per_arm * 2 + setup_fee) if media_per_arm is not None else None

        rec_m = re.search(
            r"(?:book|takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible\s+\w+\s*(?:recipients|people)?(?:\s+per\s+arm)?,\s*"
            r"with\s+(\d+)\s+available\s+per\s+arm(?:\s+in\s+total)?\s+and\s+(?:(\d+)\s+assigned\s+per\s+arm\s+per\s+day|room\s+to\s+assign\s+(\d+)\s+per\s+arm\s+each\s+day)",
            reason,
            re.I,
        )
        min_rec = int(rec_m.group(1)) if rec_m else None
        avail_rec = int(rec_m.group(2)) if rec_m else None
        daily_rec = int(rec_m.group(3) or rec_m.group(4)) if rec_m else None
        deliv_days = math.ceil(min_rec / daily_rec) if (min_rec is not None and daily_rec) else None
        total_days = (deliv_days + review_days) if (deliv_days is not None and review_days is not None) else None
        exp_date = (
            (date.fromisoformat(start_iso) + timedelta(days=total_days)).isoformat()
            if (start_iso and total_days is not None)
            else None
        )
        if media_per_arm is not None or min_rec is not None:
            slots.append(
                TestSlotSpec(
                    slot_name="Signed Test Slot",
                    source_limit_id=limit.limit_id,
                    ad_id=limit.ad_id,
                    scope_id=limit.scope_id,
                    start_date_text=start_iso,
                    media_per_arm_usd=media_per_arm,
                    setup_fee_usd=setup_fee,
                    total_test_cost_usd=total_cost,
                    min_recipients_per_arm=min_rec,
                    available_recipients_per_arm=avail_rec,
                    daily_assignments_per_arm=daily_rec,
                    review_days_after_delivery=review_days,
                    delivery_days_needed=deliv_days,
                    total_days_needed=total_days,
                    expected_result_date=exp_date,
                    meets_recipient_capacity=(avail_rec >= min_rec) if (avail_rec is not None and min_rec is not None) else None,
                    fits_deadline=(exp_date <= result_deadline) if exp_date else None,
                )
            )
    return slots


def extract_question_instructions(
    *,
    raw_question: str,
    norm_question: str,
    as_of: str,
    decision_deadline: str,
    active_limits: Iterable[ActiveAdLimitRecord],
) -> tuple[QuestionInstructions, list[AuditEvent]]:
    """Deterministically extract structured parameters from question and active ad_limits."""
    warnings: list[str] = []
    audits: list[AuditEvent] = []
    low = norm_question.lower()

    # 1. Per-ad signed contribution terms inside question ("effective on YYYY-MM-DD are $22 per qualifying unit for ad_09 and $25 for ad_11")
    per_ad_unit_value: dict[str, Decimal] = {}
    eff_m = re.search(r"published and effective on (\d{4}-\d{2}-\d{2})\s+are\s+([^\.]+)", norm_question, re.I)
    signed_terms_effective_on = eff_m.group(1) if eff_m else None
    if eff_m:
        clause = eff_m.group(2)
        for val_str, ad_id in re.findall(r"\$([0-9]+(?:\.[0-9]+)?)(?:\s+per\s+qualifying\s+\w+)?\s+for\s+(ad_\d+)", clause, re.I):
            val = to_decimal(val_str, field_name=f"per_ad_unit_value_{ad_id}")
            if val is not None:
                per_ad_unit_value[ad_id] = val

    # 2. Signed contribution terms inside active ad_limits.reason
    signed_contrib_from_limits: dict[str, Decimal] = {}
    for lim in active_limits:
        if lim.is_effective_at_cutoff and lim.signed_contribution_per_order_usd is not None:
            signed_contrib_from_limits[lim.ad_id] = lim.signed_contribution_per_order_usd

    # 3. Reservation alternative mode
    is_reservation_mode = "reservations are full-budget alternatives" in low
    rounding_rule = "floor" if ("rounding down" in low) else None

    # 4. Minimum confirmed outcomes threshold
    min_outcomes_m = re.search(r"at least\s+(\d+)\s+confirmed\s+outcomes", low)
    min_confirmed_outcomes = int(min_outcomes_m.group(1)) if min_outcomes_m else None

    # 5. Test media per arm + setup fee in question
    media_arm_m = re.search(r"at least \$([0-9]+(?:\.[0-9]+)?)\s+of media per arm", low)
    setup_fee_m = re.search(r"one-time \$([0-9]+(?:\.[0-9]+)?)\s+setup fee", low)
    test_media_per_arm = to_decimal(media_arm_m.group(1), field_name="test_media_per_arm") if media_arm_m else None
    test_setup_fee = to_decimal(setup_fee_m.group(1), field_name="test_setup_fee") if setup_fee_m else None
    estimated_test_cost: Decimal | None = None
    if test_media_per_arm is not None:
        estimated_test_cost = test_media_per_arm * Decimal("2") + (test_setup_fee or Decimal("0"))

    # 6. Result deadline stated in question ("report by January 31", "settle by December 13", "readout by February 25", "by February 25")
    ddl_m = re.search(
        r"(?:report|settle|result|readout|results?)\s+(?:by|before)\s+(?:the\s+)?((?:\d{4}-\d{2}-\d{2})|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})",
        norm_question,
        re.I,
    )
    result_deadline = (
        parse_month_day_or_iso(ddl_m.group(1), reference_as_of=as_of) if ddl_m else None
    ) or decision_deadline

    # 7. Test slots from active limits
    test_slots: list[TestSlotSpec] = []
    for lim in active_limits:
        if lim.is_effective_at_cutoff:
            test_slots.extend(
                _extract_test_slots_from_limit(
                    lim,
                    as_of=as_of,
                    result_deadline=result_deadline,
                )
            )
    if estimated_test_cost is None and len(test_slots) == 1 and test_slots[0].total_test_cost_usd is not None:
        estimated_test_cost = test_slots[0].total_test_cost_usd
        test_media_per_arm = test_slots[0].media_per_arm_usd
        test_setup_fee = test_slots[0].setup_fee_usd

    # 8. Placement approval requirements and ask flags
    placement_reqs = [
        m.group(0).strip()
        for m in re.finditer(r"Placement approval requires[^\.]+?\.", norm_question, re.I)
    ]
    requests_new_creative = any(
        w in low for w in ("new creative", "creative brief", "make a", "write a brief")
    )
    requests_ab_proposal = any(
        w in low
        for w in (
            "propose a",
            "propose an",
            "recommend a",
            "recommend an a/b",
            "design a",
            "design an",
            "what a/b test",
            "future test",
            "opening-shot test",
            "opening test",
            "opening-copy test",
        )
    )
    requests_video_ts = any(
        w in low for w in ("timestamp", "opening-shot", "opening edit", "cut that opens", "footage")
    )

    ref_deliveries = list(dict.fromkeys(re.findall(r"\bdelivery_\d+\b", norm_question)))
    ref_ads = list(dict.fromkeys(re.findall(r"\bad_\d+\b", norm_question)))

    # 9. Shared multi-ad caps ("The shared cap covers ad_135 and ad_136 together. The shared cap published and effective on YYYY-MM-DD was/is $X.")
    shared_ad_cap: SharedAdCapSpec | None = None
    shared_cover_m = re.search(
        r"The shared cap covers\s+(.+?)\s+together\.",
        norm_question,
        re.I,
    )
    shared_cap_matches = list(
        re.finditer(
            r"The shared cap published and effective on (\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$([0-9]+(?:\.[0-9]+)?)",
            norm_question,
            re.I,
        )
    )
    known_dollars: set[str] = {
        *(str(v.normalize()) for v in per_ad_unit_value.values()),
        *(str(v) for v in per_ad_unit_value.values()),
    }
    if shared_cover_m and shared_cap_matches:
        covered_ads = re.findall(r"\bad_\d+\b", shared_cover_m.group(1))
        dated_caps = [
            {"effective_on": m.group(1), "cap_usd": m.group(2)}
            for m in shared_cap_matches
        ]
        for m in shared_cap_matches:
            known_dollars.add(m.group(2))
        eligible_caps = [c for c in dated_caps if c["effective_on"] <= as_of]
        eligible_caps.sort(key=lambda c: c["effective_on"])
        chosen_cap = eligible_caps[-1] if eligible_caps else None
        shared_ad_cap = SharedAdCapSpec(
            ad_ids=covered_ads,
            effective_cap_usd=to_decimal(chosen_cap["cap_usd"], field_name="shared_cap")
            if chosen_cap
            else None,
            effective_on=chosen_cap["effective_on"] if chosen_cap else None,
            dated_caps=dated_caps,
        )

    # 10. Fixed media-plan booking options (case_293 / case_442 style)
    fixed_booking_options: list[FixedBookingOption] = []
    if "signed media plan offers" in low and "fixed booking options" in low:
        standalone_pat = re.compile(
            r"([A-Za-z ]+?):\s*spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+(ad_\d+)\s+in\s+([A-Za-z ]+?)\s+for\s+(\d+)\s+qualifying orders\s+from\s+(\d+)\s+installs\s+with\s+(\d+)\s+expected uninstalls?\.",
            re.I,
        )
        for m in standalone_pat.finditer(norm_question):
            opt_name = m.group(1).strip()
            spend = to_decimal(m.group(2), field_name="fixed_option_spend") or Decimal("0")
            known_dollars.add(m.group(2))
            ad_id = m.group(3)
            market = m.group(4).strip()
            outcomes_i = int(m.group(5))
            installs_i = int(m.group(6))
            uninstalls_i = int(m.group(7))
            fixed_booking_options.append(
                FixedBookingOption(
                    option_name=opt_name,
                    components=[
                        FixedBookingComponent(
                            market_label=market,
                            ad_id=ad_id,
                            spend_usd=spend,
                            qualifying_outcomes=outcomes_i,
                            installs=installs_i,
                            uninstalls=uninstalls_i,
                        )
                    ],
                    total_spend_usd=spend,
                    total_qualifying_outcomes=outcomes_i,
                    total_installs=installs_i,
                    total_uninstalls=uninstalls_i,
                )
            )
        bundle_m = re.search(
            r"(Two-market bundle):\s*spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+([A-Za-z ]+?)\s+(ad_\d+)\s+for\s+(\d+)\s+qualifying orders\s+and\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+([A-Za-z ]+?)\s+(ad_\d+)\s+for\s+(\d+)\.\s*"
            r"The bundle projects\s+(\d+)\s+uninstall\s+from\s+(\d+)\s+([A-Za-z ]+?)\s+installs\s+and\s+(\d+)\s+from\s+(\d+)\s+([A-Za-z ]+?)\s+installs\.",
            norm_question,
            re.I,
        )
        if bundle_m:
            s1 = to_decimal(bundle_m.group(2), field_name="bundle_s1") or Decimal("0")
            s2 = to_decimal(bundle_m.group(6), field_name="bundle_s2") or Decimal("0")
            known_dollars.add(bundle_m.group(2))
            known_dollars.add(bundle_m.group(6))
            c1 = FixedBookingComponent(
                market_label=bundle_m.group(3).strip(),
                ad_id=bundle_m.group(4),
                spend_usd=s1,
                qualifying_outcomes=int(bundle_m.group(5)),
                installs=int(bundle_m.group(11)),
                uninstalls=int(bundle_m.group(10)),
            )
            c2 = FixedBookingComponent(
                market_label=bundle_m.group(7).strip(),
                ad_id=bundle_m.group(8),
                spend_usd=s2,
                qualifying_outcomes=int(bundle_m.group(9)),
                installs=int(bundle_m.group(14)),
                uninstalls=int(bundle_m.group(13)),
            )
            standalone_names = [o.option_name for o in fixed_booking_options]
            for o in fixed_booking_options:
                o.overlaps_with.append(bundle_m.group(1).strip())
            fixed_booking_options.append(
                FixedBookingOption(
                    option_name=bundle_m.group(1).strip(),
                    components=[c1, c2],
                    total_spend_usd=s1 + s2,
                    total_qualifying_outcomes=c1.qualifying_outcomes + c2.qualifying_outcomes,
                    total_installs=c1.installs + c2.installs,
                    total_uninstalls=c1.uninstalls + c2.uninstalls,
                    overlaps_with=standalone_names,
                )
            )

    per_market_cap_m = re.search(
        r"([0-9]+(?:\.[0-9]+)?)%\s+uninstall cap in every funded market", low
    )
    per_market_secondary_cap_pct = (
        to_decimal(per_market_cap_m.group(1), field_name="per_market_secondary_cap_pct")
        if per_market_cap_m
        else None
    )

    # Sanity check for unmatched dollar amounts in question
    # Exclude the request budget mention or already extracted values
    all_question_dollars = re.findall(r"\$([0-9]+(?:\.[0-9]+)?)", norm_question)
    if test_media_per_arm is not None:
        known_dollars.add(str(test_media_per_arm.normalize()))
        known_dollars.add(str(test_media_per_arm))
    if test_setup_fee is not None:
        known_dollars.add(str(test_setup_fee.normalize()))
        known_dollars.add(str(test_setup_fee))
    # First dollar figure in question is frequently the budget/block size; flag only if unexplained extra > 1
    if len(all_question_dollars) > 1:
        unmatched = [d for d in all_question_dollars[1:] if d not in known_dollars]
        if unmatched and "signed contribution" not in low:
            warnings.append(
                f"Additional dollar amount(s) in question not bound to structured extractor slots: {unmatched}"
            )

    if warnings:
        audits.append(
            AuditEvent(
                stage="question_instruction_extraction",
                severity="warning",
                code="unparsed_question_dollars",
                message="; ".join(warnings),
                details={"warnings": warnings},
            )
        )

    return (
        QuestionInstructions(
            per_ad_unit_value_usd=per_ad_unit_value,
            signed_terms_effective_on=signed_terms_effective_on,
            signed_contribution_per_order_usd=signed_contrib_from_limits,
            shared_ad_cap=shared_ad_cap,
            fixed_booking_options=fixed_booking_options,
            per_market_secondary_cap_pct=per_market_secondary_cap_pct,
            is_reservation_alternative_mode=is_reservation_mode,
            reservation_rounding_rule=rounding_rule,
            min_confirmed_outcomes_required=min_confirmed_outcomes,
            test_media_per_arm_usd=test_media_per_arm,
            test_setup_fee_usd=test_setup_fee,
            estimated_test_cost_usd=estimated_test_cost,
            test_slot_specs=test_slots,
            placement_approval_requirements=placement_reqs,
            requests_new_creative_or_brief=requests_new_creative,
            requests_ab_proposal=requests_ab_proposal,
            requests_video_timestamp_edit=requests_video_ts,
            referenced_delivery_ids=ref_deliveries,
            referenced_ad_ids=ref_ads,
            extraction_warnings=warnings,
        ),
        audits,
    )
