"""Temporal cutoff resolution, snapshot precedence, and per-row audit provenance."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from pydantic import BaseModel, Field

from data_foundation.quality_and_pooling import (
    classify_outcome_quality,
    outcome_authoritativeness_tier,
)
from src.data.canonical_models import (
    ABTest,
    AdLimit,
    Delivery,
    EvidenceRecord,
    OutcomeReport,
    SecondaryMetric,
    VideoSegmentMetric,
)
from src.data.sqlalchemy_models import SQLAlchemyRepository


class RowAuditDecision(BaseModel):
    """Explicit inclusion, supersession, or temporal exclusion decision for one source row."""

    table: Literal[
        "outcome_reports",
        "secondary_reports",
        "ad_limits",
        "deliveries",
        "ab_tests",
        "video_segment_metrics",
    ]
    source_id: str
    group_key: str
    status: Literal[
        "included",
        "superseded",
        "excluded_future_reported",
        "held_upcoming_not_effective",
        "excluded_quality",
    ]
    reason: str
    authoritativeness_tier: int | None = None
    superseded_by: str | None = None
    reported_on: str | None = None
    effective_on: str | None = None


class OutcomeResolutionResult(BaseModel):
    """Resolved authoritative outcome/funnel snapshots plus per-row audit decisions."""

    selected: list[OutcomeReport] = Field(default_factory=list)
    row_decisions: list[RowAuditDecision] = Field(default_factory=list)


class SecondaryResolutionResult(BaseModel):
    """Resolved authoritative secondary metric snapshots plus per-row audit decisions."""

    selected: list[SecondaryMetric] = Field(default_factory=list)
    row_decisions: list[RowAuditDecision] = Field(default_factory=list)


class AdLimitResolutionResult(BaseModel):
    """Resolved active and upcoming ad_limits plus per-row audit decisions."""

    active: list[AdLimit] = Field(default_factory=list)
    upcoming: list[AdLimit] = Field(default_factory=list)
    row_decisions: list[RowAuditDecision] = Field(default_factory=list)


class CaseTemporalAudit(BaseModel):
    """Complete as_of temporal audit across all records belonging to one case."""

    case_id: str
    as_of: str
    deliveries: list[Delivery] = Field(default_factory=list)
    outcomes: OutcomeResolutionResult
    secondary: SecondaryResolutionResult
    ad_limits: AdLimitResolutionResult
    ab_tests: list[ABTest] = Field(default_factory=list)
    video_segments: list[VideoSegmentMetric] = Field(default_factory=list)
    all_row_decisions: list[RowAuditDecision] = Field(default_factory=list)


def _round2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class ReportVersionResolver:
    """Enforces reported_on <= as_of, effective_on <= as_of, and signed snapshot precedence."""

    def resolve_outcome_reports(
        self,
        reports: Sequence[OutcomeReport],
        *,
        as_of: str,
    ) -> OutcomeResolutionResult:
        decisions: list[RowAuditDecision] = []
        eligible_by_group: dict[tuple[str, str], list[OutcomeReport]] = defaultdict(list)

        for r in reports:
            group_key = f"{r.delivery_id}:{r.event}"
            tier = outcome_authoritativeness_tier(r.norm_measurement_definition)
            if r.reported_on > as_of:
                decisions.append(
                    RowAuditDecision(
                        table="outcome_reports",
                        source_id=r.report_id,
                        group_key=group_key,
                        status="excluded_future_reported",
                        reason=(
                            f"Excluded {r.report_id}: reported_on={r.reported_on} > as_of={as_of}."
                        ),
                        authoritativeness_tier=tier,
                        reported_on=r.reported_on,
                    )
                )
                continue
            eligible_by_group[(r.delivery_id, r.event)].append(r)

        selected: list[OutcomeReport] = []
        for (delivery_id, event), group in sorted(eligible_by_group.items()):
            group_key = f"{delivery_id}:{event}"
            ranked = sorted(
                group,
                key=lambda x: (
                    outcome_authoritativeness_tier(x.norm_measurement_definition),
                    1 if x.count is not None else 0,
                    x.reported_on,
                    x.report_id,
                ),
            )
            chosen = ranked[-1]
            chosen_tier = outcome_authoritativeness_tier(chosen.norm_measurement_definition)
            q_flags = classify_outcome_quality(
                report_id=chosen.report_id,
                event=chosen.event,
                stage=chosen.stage,
                count=chosen.count,
                settles_on=chosen.settles_on,
                norm_definition=chosen.norm_measurement_definition,
                as_of=as_of,
            )
            enriched = chosen.model_copy(
                update={
                    "status": "confirmed" if chosen.count is not None else "pending",
                    "is_placeholder": bool(q_flags["is_placeholder"]),
                    "is_partial_export": bool(q_flags["is_partial_export"]),
                    "is_provisional_unreconciled": bool(q_flags["is_provisional_unreconciled"]),
                    "is_reconciled": bool(q_flags["is_reconciled"]),
                }
            )
            selected.append(enriched)
            decisions.append(
                RowAuditDecision(
                    table="outcome_reports",
                    source_id=chosen.report_id,
                    group_key=group_key,
                    status="included",
                    reason=(
                        f"Selected {chosen.report_id} (authoritativeness tier {chosen_tier}, "
                        f"reported_on={chosen.reported_on}, count={chosen.count}) for ({delivery_id}, {event})."
                    ),
                    authoritativeness_tier=chosen_tier,
                    reported_on=chosen.reported_on,
                )
            )
            for sup in ranked[:-1]:
                sup_tier = outcome_authoritativeness_tier(sup.norm_measurement_definition)
                if sup_tier < chosen_tier:
                    reason = (
                        f"Superseded by {chosen.report_id}: lower authoritativeness tier "
                        f"({sup_tier} < {chosen_tier}); unreconciled or lower-tier snapshot "
                        f"({sup.reported_on}) cannot override authoritative snapshot ({chosen.reported_on})."
                    )
                else:
                    reason = (
                        f"Superseded by {chosen.report_id}: newer or non-null snapshot at tier "
                        f"{sup_tier} ({chosen.reported_on} vs {sup.reported_on})."
                    )
                decisions.append(
                    RowAuditDecision(
                        table="outcome_reports",
                        source_id=sup.report_id,
                        group_key=group_key,
                        status="superseded",
                        reason=reason,
                        authoritativeness_tier=sup_tier,
                        superseded_by=chosen.report_id,
                        reported_on=sup.reported_on,
                    )
                )

        return OutcomeResolutionResult(selected=selected, row_decisions=decisions)

    def resolve_secondary_reports(
        self,
        reports: Sequence[SecondaryMetric],
        *,
        as_of: str,
        target_metric: str | None = None,
        operator: str | None = None,
        limit_pct: Decimal | None = None,
    ) -> SecondaryResolutionResult:
        if operator is not None and operator not in {"<=", ">="}:
            raise ValueError(f"Unsupported secondary_operator: {operator!r}; expected '<=' or '>='")

        decisions: list[RowAuditDecision] = []
        eligible_by_group: dict[tuple[str, str], list[SecondaryMetric]] = defaultdict(list)

        for r in reports:
            group_key = f"{r.delivery_id}:{r.metric}"
            if r.reported_on > as_of:
                decisions.append(
                    RowAuditDecision(
                        table="secondary_reports",
                        source_id=r.report_id,
                        group_key=group_key,
                        status="excluded_future_reported",
                        reason=(
                            f"Excluded {r.report_id}: reported_on={r.reported_on} > as_of={as_of}."
                        ),
                        reported_on=r.reported_on,
                    )
                )
                continue
            eligible_by_group[(r.delivery_id, r.metric)].append(r)

        selected: list[SecondaryMetric] = []
        for (delivery_id, metric), group in sorted(eligible_by_group.items()):
            group_key = f"{delivery_id}:{metric}"
            ranked = sorted(
                group,
                key=lambda x: (
                    x.reported_on,
                    1 if x.numerator is not None else 0,
                    x.report_id,
                ),
            )
            chosen = ranked[-1]
            if chosen.numerator is None:
                status, rate_pct, meets = "pending", None, None
            elif chosen.denominator is None or chosen.denominator == 0:
                status, rate_pct, meets = "unavailable", None, None
            else:
                exact_pct = (Decimal(chosen.numerator) / Decimal(chosen.denominator)) * Decimal("100")
                rate_pct = _round2(exact_pct)
                status = "confirmed"
                is_target = target_metric is None or metric == target_metric
                if is_target and operator is not None and limit_pct is not None:
                    meets = exact_pct <= limit_pct if operator == "<=" else exact_pct >= limit_pct
                elif not is_target:
                    meets = None
                else:
                    meets = chosen.meets_limit

            selected.append(
                chosen.model_copy(
                    update={"rate_pct": rate_pct, "status": status, "meets_limit": meets}
                )
            )
            decisions.append(
                RowAuditDecision(
                    table="secondary_reports",
                    source_id=chosen.report_id,
                    group_key=group_key,
                    status="included",
                    reason=(
                        f"Selected {chosen.report_id} (reported_on={chosen.reported_on}, "
                        f"status={status}) for ({delivery_id}, {metric})."
                    ),
                    reported_on=chosen.reported_on,
                )
            )
            for sup in ranked[:-1]:
                decisions.append(
                    RowAuditDecision(
                        table="secondary_reports",
                        source_id=sup.report_id,
                        group_key=group_key,
                        status="superseded",
                        reason=(
                            f"Superseded by {chosen.report_id} ({chosen.reported_on} vs {sup.reported_on})."
                        ),
                        superseded_by=chosen.report_id,
                        reported_on=sup.reported_on,
                    )
                )

        return SecondaryResolutionResult(selected=selected, row_decisions=decisions)

    def resolve_ad_limits(
        self,
        limits: Sequence[AdLimit],
        *,
        as_of: str,
    ) -> AdLimitResolutionResult:
        decisions: list[RowAuditDecision] = []
        active_by_pair: dict[tuple[str, str], list[AdLimit]] = defaultdict(list)
        upcoming: list[AdLimit] = []

        for lim in limits:
            group_key = f"{lim.scope_id}:{lim.ad_id}"
            if lim.reported_on > as_of:
                decisions.append(
                    RowAuditDecision(
                        table="ad_limits",
                        source_id=lim.limit_id,
                        group_key=group_key,
                        status="excluded_future_reported",
                        reason=(
                            f"Excluded {lim.limit_id}: reported_on={lim.reported_on} > as_of={as_of}."
                        ),
                        reported_on=lim.reported_on,
                        effective_on=lim.effective_on,
                    )
                )
                continue
            if lim.effective_on > as_of:
                upcoming.append(lim)
                decisions.append(
                    RowAuditDecision(
                        table="ad_limits",
                        source_id=lim.limit_id,
                        group_key=group_key,
                        status="held_upcoming_not_effective",
                        reason=(
                            f"Held {lim.limit_id} as upcoming: reported_on={lim.reported_on} <= as_of={as_of} "
                            f"but effective_on={lim.effective_on} > as_of={as_of}."
                        ),
                        reported_on=lim.reported_on,
                        effective_on=lim.effective_on,
                    )
                )
                continue
            active_by_pair[(lim.scope_id, lim.ad_id)].append(lim)

        active: list[AdLimit] = []
        for (scope_id, ad_id), group in sorted(active_by_pair.items()):
            group_key = f"{scope_id}:{ad_id}"
            ranked = sorted(group, key=lambda x: (x.effective_on, x.reported_on, x.limit_id))
            chosen = ranked[-1]
            active.append(chosen)
            decisions.append(
                RowAuditDecision(
                    table="ad_limits",
                    source_id=chosen.limit_id,
                    group_key=group_key,
                    status="included",
                    reason=(
                        f"Selected active {chosen.limit_id} (effective_on={chosen.effective_on}, "
                        f"reported_on={chosen.reported_on}) for ({scope_id}, {ad_id})."
                    ),
                    reported_on=chosen.reported_on,
                    effective_on=chosen.effective_on,
                )
            )
            for sup in ranked[:-1]:
                decisions.append(
                    RowAuditDecision(
                        table="ad_limits",
                        source_id=sup.limit_id,
                        group_key=group_key,
                        status="superseded",
                        reason=(
                            f"Superseded by {chosen.limit_id} (effective_on={chosen.effective_on} vs {sup.effective_on})."
                        ),
                        superseded_by=chosen.limit_id,
                        reported_on=sup.reported_on,
                        effective_on=sup.effective_on,
                    )
                )

        return AdLimitResolutionResult(active=active, upcoming=upcoming, row_decisions=decisions)

    def audit_case(self, repo: SQLAlchemyRepository, case_id: str) -> CaseTemporalAudit:
        """Run complete temporal resolution across all records for one case_id."""
        req = repo.get_request(case_id)
        scopes = repo.get_case_scopes(case_id)
        scope_ids = [s.scope_id for s in scopes]
        raw_deliveries = repo.get_deliveries_for_scopes(scope_ids)

        all_decisions: list[RowAuditDecision] = []
        valid_deliveries: list[Delivery] = []
        for d in raw_deliveries:
            if d.delivery_date > req.as_of:
                all_decisions.append(
                    RowAuditDecision(
                        table="deliveries",
                        source_id=d.delivery_id,
                        group_key=f"{d.scope_id}:{d.ad_id}",
                        status="excluded_future_reported",
                        reason=f"Excluded {d.delivery_id}: delivery_date={d.delivery_date} > as_of={req.as_of}.",
                        reported_on=d.delivery_date,
                    )
                )
            else:
                valid_deliveries.append(d)
                all_decisions.append(
                    RowAuditDecision(
                        table="deliveries",
                        source_id=d.delivery_id,
                        group_key=f"{d.scope_id}:{d.ad_id}",
                        status="included",
                        reason=f"Included {d.delivery_id}: delivery_date={d.delivery_date} <= as_of={req.as_of}.",
                        reported_on=d.delivery_date,
                    )
                )

        del_ids = [d.delivery_id for d in valid_deliveries]
        outcomes_res = self.resolve_outcome_reports(
            repo.get_outcome_reports(del_ids), as_of=req.as_of
        )
        sec_res = self.resolve_secondary_reports(
            repo.get_secondary_metrics(del_ids),
            as_of=req.as_of,
            target_metric=req.secondary_metric,
            operator=req.secondary_operator,
            limit_pct=req.secondary_limit_pct,
        )
        lim_res = self.resolve_ad_limits(repo.get_ad_limits(scope_ids), as_of=req.as_of)

        ab_tests: list[ABTest] = []
        for t in repo.get_ab_tests(del_ids):
            if t.reported_on > req.as_of:
                all_decisions.append(
                    RowAuditDecision(
                        table="ab_tests",
                        source_id=t.comparison_id,
                        group_key=t.comparison_id,
                        status="excluded_future_reported",
                        reason=f"Excluded {t.comparison_id}: reported_on={t.reported_on} > as_of={req.as_of}.",
                        reported_on=t.reported_on,
                    )
                )
            else:
                ab_tests.append(t)
                all_decisions.append(
                    RowAuditDecision(
                        table="ab_tests",
                        source_id=t.comparison_id,
                        group_key=t.comparison_id,
                        status="included",
                        reason=f"Included {t.comparison_id}: reported_on={t.reported_on} <= as_of={req.as_of}.",
                        reported_on=t.reported_on,
                    )
                )

        vsm_list: list[VideoSegmentMetric] = []
        for v in repo.get_video_segment_metrics(del_ids):
            if v.reported_on > req.as_of:
                all_decisions.append(
                    RowAuditDecision(
                        table="video_segment_metrics",
                        source_id=v.segment_report_id,
                        group_key=v.delivery_id,
                        status="excluded_future_reported",
                        reason=f"Excluded {v.segment_report_id}: reported_on={v.reported_on} > as_of={req.as_of}.",
                        reported_on=v.reported_on,
                    )
                )
            else:
                vsm_list.append(v)
                all_decisions.append(
                    RowAuditDecision(
                        table="video_segment_metrics",
                        source_id=v.segment_report_id,
                        group_key=v.delivery_id,
                        status="included",
                        reason=f"Included {v.segment_report_id}: reported_on={v.reported_on} <= as_of={req.as_of}.",
                        reported_on=v.reported_on,
                    )
                )

        all_decisions.extend(outcomes_res.row_decisions)
        all_decisions.extend(sec_res.row_decisions)
        all_decisions.extend(lim_res.row_decisions)

        return CaseTemporalAudit(
            case_id=case_id,
            as_of=req.as_of,
            deliveries=valid_deliveries,
            outcomes=outcomes_res,
            secondary=sec_res,
            ad_limits=lim_res,
            ab_tests=ab_tests,
            video_segments=vsm_list,
            all_row_decisions=all_decisions,
        )


def to_evidence_records(decisions: Sequence[RowAuditDecision]) -> list[EvidenceRecord]:
    """Convert RowAuditDecisions into canonical EvidenceRecord provenance objects."""
    table_to_type = {
        "outcome_reports": "outcome_report",
        "secondary_reports": "secondary_metric",
        "ad_limits": "ad_limit",
        "deliveries": "delivery",
        "ab_tests": "ab_test",
        "video_segment_metrics": "video_segment",
    }
    records: list[EvidenceRecord] = []
    for d in decisions:
        included = d.status == "included"
        records.append(
            EvidenceRecord(
                source_id=d.source_id,
                record_type=table_to_type[d.table],  # type: ignore[arg-type]
                detail=d.reason,
                as_of_valid=d.status != "excluded_future_reported",
                reported_on=d.reported_on,
                effective_on=d.effective_on,
                included=included,
                exclusion_reason=None if included else d.reason,
                payload={
                    "status": d.status,
                    "group_key": d.group_key,
                    "superseded_by": d.superseded_by,
                    "authoritativeness_tier": d.authoritativeness_tier,
                },
            )
        )
    return records
