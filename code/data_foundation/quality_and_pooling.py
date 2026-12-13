"""Deterministic metric quality checks and delivery pooling validation."""

from __future__ import annotations

from typing import Literal

from .models import AuditEvent


def outcome_authoritativeness_tier(norm_definition: str | None) -> int:
    """Rank outcome snapshots so signed reconciliations never lose to noisy dashboard exports.

    Higher tier = more authoritative at identical or later dates.
    Tier 3: Explicit signed reconciliation / final unique qualifying outcomes / return reconciliation.
    Tier 2: Standard settled report (no provisional/placeholder/operational export marker).
    Tier 1: Open qualification review / migration reconciliation pending / provisional.
    Tier 0: Unreconciled operational dashboard export / dashboard placeholder / partial export.
    """
    if not norm_definition:
        return 2
    low = norm_definition.lower()
    if (
        "dashboard placeholder" in low
        or "operational dashboard export" in low
        or "provisional browser-session" in low
        or "planning attribution" in low
        or "incomplete" in low
        or "partial export" in low
    ):
        return 0
    if (
        "qualification review still open" in low
        or "migration reconciliation pending" in low
    ):
        return 1
    if (
        "signed review replacing" in low
        or "signed seven-day reconciliation" in low
        or "signed return reconciliation" in low
        or "final unique qualifying outcomes" in low
        or "reconciled unique qualifying" in low
        or "final attributed outcome" in low
    ):
        return 3
    return 2


def classify_outcome_quality(
    *,
    report_id: str,
    event: str,
    stage: str,
    count: int | None,
    settles_on: str | None,
    norm_definition: str | None,
    as_of: str,
) -> dict[str, object]:
    """Return structured quality flags and warnings for an outcome/funnel snapshot."""
    low = (norm_definition or "").lower()
    warnings: list[str] = []

    is_placeholder = (
        event == "dashboard_display_count"
        or "dashboard placeholder" in low
        or "planning attribution" in low
    )
    is_partial_export = (
        "incomplete" in low
        or "partial export" in low
        or "first six hours" in low
    )
    is_provisional_unreconciled = (
        count is None
        or "operational dashboard export" in low
        or "provisional" in low
        or "qualification review still open" in low
        or "migration reconciliation pending" in low
    )
    is_reconciled = (
        "signed review replacing" in low
        or "signed seven-day reconciliation" in low
        or "signed return reconciliation" in low
        or "final unique qualifying outcomes" in low
        or "reconciled unique qualifying" in low
        or "final attributed outcome" in low
    )

    if is_placeholder:
        warnings.append(f"{report_id} ({event}) is a dashboard/planning placeholder, not a qualifying outcome.")
    if is_partial_export:
        warnings.append(f"{report_id} ({event}) reflects an incomplete or partial export window.")
    if "operational dashboard export" in low:
        warnings.append(f"{report_id} ({event}) is an unreconciled operational export with repeats/pending checks.")
    if count is None:
        if settles_on and settles_on <= as_of:
            warnings.append(f"{report_id} ({event}) has NULL count despite settles_on={settles_on} <= as_of={as_of}.")
        else:
            warnings.append(f"{report_id} ({event}) is pending at as_of={as_of} (settles_on={settles_on}).")

    if stage == "funnel" and event in {"dashboard_display_count", "planning_deck_credited_outcomes"}:
        warnings.append(f"{report_id} should not be substituted for signed stage='outcome' records.")

    return {
        "is_placeholder": is_placeholder,
        "is_partial_export": is_partial_export,
        "is_provisional_unreconciled": is_provisional_unreconciled,
        "is_reconciled": is_reconciled,
        "quality_warnings": warnings,
    }


_NON_POOLABLE_PHRASES = (
    "automatic audience expansion",
    "refill delivery",
    "scope recorded separately",
    "unlinked roster",
    "repeat shoppers",
    "legacy crm",
    "already exposed households",
    "do not share the first-install eligibility",
    "draft-to-publish dashboard",
    "added seven returns",
    "replay accounts",
)

_POOLABLE_PHRASES = (
    "disjoint subjects",
    "one eligible assignment per subject",
    "mutually exclusive assignment roster",
)


def validate_delivery_pooling(
    *,
    delivery_ids: list[str],
    norm_assignment_methods: list[str],
    context_label: str,
) -> tuple[Literal["single_delivery", "poolable", "not_poolable"], str | None, list[AuditEvent]]:
    """Deterministically validate whether multiple deliveries may be pooled.

    Uses A/B assignment reconciliation notes when present; multi-delivery sets without
    verified disjoint assignment are conservatively marked 'not_poolable'.
    """
    unique_ids = list(dict.fromkeys(delivery_ids))
    if len(unique_ids) <= 1:
        return "single_delivery", None, []

    combined = " ".join(m.lower() for m in norm_assignment_methods if m)
    audits: list[AuditEvent] = []

    for phrase in _NON_POOLABLE_PHRASES:
        if phrase in combined:
            reason = f"Confounded or non-disjoint multi-delivery block detected ({phrase}). Do not pool."
            audits.append(
                AuditEvent(
                    stage="delivery_pooling_validation",
                    severity="warning",
                    code="non_poolable_deliveries",
                    message=f"{context_label}: {reason}",
                    details={"delivery_ids": unique_ids, "matched_phrase": phrase},
                )
            )
            return "not_poolable", reason, audits

    for phrase in _POOLABLE_PHRASES:
        if phrase in combined:
            reason = f"Verified disjoint roster reconciliation ({phrase}); safe to pool."
            audits.append(
                AuditEvent(
                    stage="delivery_pooling_validation",
                    severity="info",
                    code="poolable_deliveries_verified",
                    message=f"{context_label}: {reason}",
                    details={"delivery_ids": unique_ids, "matched_phrase": phrase},
                )
            )
            return "poolable", reason, audits

    if not combined:
        reason = "Multiple deliveries in same scope/ad without disjoint roster verification."
    else:
        reason = "Multiple deliveries present without explicit disjoint-subject verification."
    audits.append(
        AuditEvent(
            stage="delivery_pooling_validation",
            severity="warning",
            code="unverified_multi_delivery",
            message=f"{context_label}: {reason}",
            details={"delivery_ids": unique_ids},
        )
    )
    return "not_poolable", reason, audits
