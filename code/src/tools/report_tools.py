"""Category 4: Outcome & Secondary Report resolution tools (10 tools)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from data_foundation.quality_and_pooling import (
    classify_outcome_quality,
    outcome_authoritativeness_tier,
)
from src.data.quality_report import build_data_quality_report
from src.data.temporal_audit import ReportVersionResolver
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    open_repository,
    registered_tool,
    resolve_settings,
)


class LoadReportsInput(BaseModel):
    case_id: str | None = None
    delivery_ids: list[str] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_deliveries(self) -> LoadReportsInput:
        if (not self.case_id or not self.case_id.strip()) and not self.delivery_ids:
            raise ValueError("Either 'case_id' or 'delivery_ids' must be provided.")
        return self


class LoadReportsOutput(ToolOutputBase):
    reports: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


class ResolveReportVersionsOutput(ToolOutputBase):
    case_id: str
    as_of: str
    selected_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    selected_secondary: list[dict[str, Any]] = Field(default_factory=list)
    row_decisions: list[dict[str, Any]] = Field(default_factory=list)


class ResolveProvisionalReportsOutput(ToolOutputBase):
    case_id: str
    as_of: str
    provisional_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    pending_secondary: list[dict[str, Any]] = Field(default_factory=list)


class ResolveSettledReportsOutput(ToolOutputBase):
    case_id: str
    as_of: str
    decision_deadline: str
    settled_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    settled_secondary: list[dict[str, Any]] = Field(default_factory=list)
    unsettled_report_ids: list[str] = Field(default_factory=list)


class FilterReportsAsOfInput(CaseToolInput):
    as_of: str | None = None


class FilterReportsAsOfOutput(ToolOutputBase):
    case_id: str
    as_of: str
    included_outcome_reports: list[dict[str, Any]] = Field(default_factory=list)
    excluded_outcome_reports: list[dict[str, Any]] = Field(default_factory=list)
    included_secondary_reports: list[dict[str, Any]] = Field(default_factory=list)
    excluded_secondary_reports: list[dict[str, Any]] = Field(default_factory=list)


class ValidateReportEffectiveDatesOutput(ToolOutputBase):
    case_id: str
    as_of: str
    decision_deadline: str
    valid: bool
    violations: list[str] = Field(default_factory=list)
    pending_settlement_ids: list[str] = Field(default_factory=list)
    active_ad_limit_ids: list[str] = Field(default_factory=list)
    upcoming_ad_limit_ids: list[str] = Field(default_factory=list)
    excluded_future_ad_limit_ids: list[str] = Field(default_factory=list)


class ReconcileOutcomeReportsOutput(ToolOutputBase):
    case_id: str
    reconciled: list[dict[str, Any]] = Field(default_factory=list)
    superseded_decisions: list[dict[str, Any]] = Field(default_factory=list)


class ValidateMetricQualityInput(CaseToolInput):
    include_dataset_quality_report: bool = False


class ValidateMetricQualityOutput(ToolOutputBase):
    case_id: str
    quality_flags: list[dict[str, Any]] = Field(default_factory=list)
    dataset_quality_summary: dict[str, Any] | None = None


class AggregateValidMetricsOutput(ToolOutputBase):
    case_id: str
    variant_summaries: list[dict[str, Any]] = Field(default_factory=list)
    blocked_pairs: list[dict[str, Any]] = Field(default_factory=list)


def _resolve_delivery_ids_for_reports(params: LoadReportsInput) -> list[str]:
    if params.delivery_ids:
        return list(params.delivery_ids)
    assert params.case_id is not None
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        return [d.delivery_id for d in repo.get_deliveries_for_case(params.case_id)]


@registered_tool(
    name="load_outcome_reports",
    category="report",
    description="Load raw outcome_reports rows for a case_id or explicit delivery_ids.",
    input_schema=LoadReportsInput,
    output_schema=LoadReportsOutput,
)
def load_outcome_reports(params: LoadReportsInput) -> LoadReportsOutput:
    del_ids = _resolve_delivery_ids_for_reports(params)
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        reports = repo.get_outcome_reports(del_ids)
    return LoadReportsOutput(
        reports=dump_models(reports),
        count=len(reports),
        source_ids=dedupe_source_ids(params.case_id, [r.report_id for r in reports]),
    )


@registered_tool(
    name="load_secondary_reports",
    category="report",
    description="Load raw secondary_reports rows for a case_id or explicit delivery_ids.",
    input_schema=LoadReportsInput,
    output_schema=LoadReportsOutput,
)
def load_secondary_reports(params: LoadReportsInput) -> LoadReportsOutput:
    del_ids = _resolve_delivery_ids_for_reports(params)
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        reports = repo.get_secondary_metrics(del_ids)
    return LoadReportsOutput(
        reports=dump_models(reports),
        count=len(reports),
        source_ids=dedupe_source_ids(params.case_id, [r.report_id for r in reports]),
    )


@registered_tool(
    name="resolve_report_versions",
    category="report",
    description="Resolve authoritative outcome and secondary report snapshots as_of using tier precedence and row audit decisions.",
    input_schema=CaseToolInput,
    output_schema=ResolveReportVersionsOutput,
)
def resolve_report_versions(params: CaseToolInput) -> ResolveReportVersionsOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        audit = ReportVersionResolver().audit_case(repo, params.case_id)
    return ResolveReportVersionsOutput(
        case_id=audit.case_id,
        as_of=audit.as_of,
        selected_outcomes=dump_models(audit.outcomes.selected),
        selected_secondary=dump_models(audit.secondary.selected),
        row_decisions=dump_models(audit.all_row_decisions),
        source_ids=dedupe_source_ids(
            audit.case_id,
            [r.report_id for r in audit.outcomes.selected],
            [r.report_id for r in audit.secondary.selected],
        ),
    )


@registered_tool(
    name="resolve_provisional_reports",
    category="report",
    description="Identify provisional, placeholder, partial-export, or pending reports at as_of.",
    input_schema=CaseToolInput,
    output_schema=ResolveProvisionalReportsOutput,
)
def resolve_provisional_reports(params: CaseToolInput) -> ResolveProvisionalReportsOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        audit = ReportVersionResolver().audit_case(repo, params.case_id)

    provisional: list[dict[str, Any]] = []
    for o in audit.outcomes.selected:
        if (
            o.status == "pending"
            or o.is_placeholder
            or o.is_partial_export
            or o.is_provisional_unreconciled
        ):
            provisional.append(o.model_dump(mode="json"))

    pending_sec = [s.model_dump(mode="json") for s in audit.secondary.selected if s.status != "confirmed"]
    return ResolveProvisionalReportsOutput(
        case_id=audit.case_id,
        as_of=audit.as_of,
        provisional_outcomes=provisional,
        pending_secondary=pending_sec,
        source_ids=dedupe_source_ids(
            audit.case_id,
            [p["report_id"] for p in provisional],
            [p["report_id"] for p in pending_sec],
        ),
    )


@registered_tool(
    name="resolve_settled_reports",
    category="report",
    description="Return confirmed outcome and secondary snapshots settled by as_of and flag unsettled reports.",
    input_schema=CaseToolInput,
    output_schema=ResolveSettledReportsOutput,
)
def resolve_settled_reports(params: CaseToolInput) -> ResolveSettledReportsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    settled_out: list[dict[str, Any]] = []
    settled_sec: list[dict[str, Any]] = []
    unsettled_ids: list[str] = []

    for d in pkg.deliveries:
        if d.target_outcome is not None:
            if d.target_outcome.status == "confirmed":
                settled_out.append(d.target_outcome.model_dump(mode="json"))
            else:
                unsettled_ids.append(d.target_outcome.report_id)
        if d.target_secondary is not None:
            if d.target_secondary.status == "confirmed":
                settled_sec.append(d.target_secondary.model_dump(mode="json"))
            else:
                unsettled_ids.append(d.target_secondary.report_id)

    return ResolveSettledReportsOutput(
        case_id=pkg.case_id,
        as_of=pkg.as_of,
        decision_deadline=pkg.request.decision_deadline,
        settled_outcomes=settled_out,
        settled_secondary=settled_sec,
        unsettled_report_ids=dedupe_source_ids(unsettled_ids),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [r["report_id"] for r in settled_out],
            [r["report_id"] for r in settled_sec],
            unsettled_ids,
        ),
    )


@registered_tool(
    name="filter_reports_as_of",
    category="report",
    description="Strictly partition outcome and secondary reports by reported_on <= as_of cutoff.",
    input_schema=FilterReportsAsOfInput,
    output_schema=FilterReportsAsOfOutput,
)
def filter_reports_as_of(params: FilterReportsAsOfInput) -> FilterReportsAsOfOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        req = repo.get_request(params.case_id)
        cutoff = params.as_of or req.as_of
        del_ids = [d.delivery_id for d in repo.get_deliveries_for_case(params.case_id)]
        raw_out = repo.get_outcome_reports(del_ids)
        raw_sec = repo.get_secondary_metrics(del_ids)

    inc_out = [r.model_dump(mode="json") for r in raw_out if r.reported_on <= cutoff]
    exc_out = [r.model_dump(mode="json") for r in raw_out if r.reported_on > cutoff]
    inc_sec = [r.model_dump(mode="json") for r in raw_sec if r.reported_on <= cutoff]
    exc_sec = [r.model_dump(mode="json") for r in raw_sec if r.reported_on > cutoff]
    return FilterReportsAsOfOutput(
        case_id=req.case_id,
        as_of=cutoff,
        included_outcome_reports=inc_out,
        excluded_outcome_reports=exc_out,
        included_secondary_reports=inc_sec,
        excluded_secondary_reports=exc_sec,
        source_ids=dedupe_source_ids(
            req.case_id,
            [r["report_id"] for r in inc_out],
            [r["report_id"] for r in inc_sec],
        ),
    )


@registered_tool(
    name="validate_report_effective_dates",
    category="report",
    description="Validate report settles_on >= reported_on and ad_limits effective_on <= as_of rules.",
    input_schema=CaseToolInput,
    output_schema=ValidateReportEffectiveDatesOutput,
)
def validate_report_effective_dates(
    params: CaseToolInput,
) -> ValidateReportEffectiveDatesOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        req = repo.get_request(params.case_id)
        audit = ReportVersionResolver().audit_case(repo, params.case_id)

    violations: list[str] = []
    pending_settlement: list[str] = []

    for r in audit.outcomes.selected:
        if r.settles_on is not None:
            if r.settles_on < r.reported_on:
                violations.append(
                    f"{r.report_id}: settles_on={r.settles_on} < reported_on={r.reported_on}."
                )
            if r.settles_on > req.as_of and r.count is None:
                pending_settlement.append(r.report_id)

    for s in audit.secondary.selected:
        if s.settles_on is not None:
            if s.settles_on < s.reported_on:
                violations.append(
                    f"{s.report_id}: settles_on={s.settles_on} < reported_on={s.reported_on}."
                )
            if s.settles_on > req.as_of and s.numerator is None:
                pending_settlement.append(s.report_id)

    active_limit_ids: list[str] = []
    for lim in audit.ad_limits.active:
        active_limit_ids.append(lim.limit_id)
        if lim.reported_on > req.as_of:
            violations.append(
                f"{lim.limit_id}: active ad_limit reported_on={lim.reported_on} > as_of={req.as_of}."
            )
        if lim.effective_on > req.as_of:
            violations.append(
                f"{lim.limit_id}: active ad_limit effective_on={lim.effective_on} > as_of={req.as_of}."
            )

    upcoming_limit_ids: list[str] = []
    for lim in audit.ad_limits.upcoming:
        upcoming_limit_ids.append(lim.limit_id)
        if lim.reported_on > req.as_of:
            violations.append(
                f"{lim.limit_id}: upcoming ad_limit reported_on={lim.reported_on} > as_of={req.as_of}."
            )

    excluded_limit_ids = [
        dec.source_id
        for dec in audit.ad_limits.row_decisions
        if dec.status == "excluded_future_reported"
    ]

    return ValidateReportEffectiveDatesOutput(
        case_id=req.case_id,
        as_of=req.as_of,
        decision_deadline=req.decision_deadline,
        valid=len(violations) == 0,
        violations=violations,
        pending_settlement_ids=dedupe_source_ids(pending_settlement),
        active_ad_limit_ids=dedupe_source_ids(active_limit_ids),
        upcoming_ad_limit_ids=dedupe_source_ids(upcoming_limit_ids),
        excluded_future_ad_limit_ids=dedupe_source_ids(excluded_limit_ids),
        source_ids=dedupe_source_ids(
            req.case_id,
            [r.report_id for r in audit.outcomes.selected],
            [s.report_id for s in audit.secondary.selected],
            active_limit_ids,
        ),
    )


@registered_tool(
    name="reconcile_outcome_reports",
    category="report",
    description="Reconcile duplicate outcome snapshots using authoritativeness tiers so signed reconciliations beat noisy exports.",
    input_schema=CaseToolInput,
    output_schema=ReconcileOutcomeReportsOutput,
)
def reconcile_outcome_reports(params: CaseToolInput) -> ReconcileOutcomeReportsOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        req = repo.get_request(params.case_id)
        del_ids = [d.delivery_id for d in repo.get_deliveries_for_case(params.case_id)]
        outcomes = repo.get_outcome_reports(del_ids)
    res = ReportVersionResolver().resolve_outcome_reports(outcomes, as_of=req.as_of)

    reconciled = [
        {
            **r.model_dump(mode="json"),
            "authoritativeness_tier": outcome_authoritativeness_tier(r.norm_measurement_definition),
        }
        for r in res.selected
    ]
    superseded = [
        d.model_dump(mode="json") for d in res.row_decisions if d.status == "superseded"
    ]
    return ReconcileOutcomeReportsOutput(
        case_id=req.case_id,
        reconciled=reconciled,
        superseded_decisions=superseded,
        source_ids=dedupe_source_ids(req.case_id, [r.report_id for r in res.selected]),
    )


@registered_tool(
    name="validate_metric_quality",
    category="report",
    description="Run deterministic quality classification for placeholders, partial exports, and pending reports.",
    input_schema=ValidateMetricQualityInput,
    output_schema=ValidateMetricQualityOutput,
)
def validate_metric_quality(params: ValidateMetricQualityInput) -> ValidateMetricQualityOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        audit = ReportVersionResolver().audit_case(repo, params.case_id)

    flags: list[dict[str, Any]] = []
    all_warnings: list[str] = []
    for r in audit.outcomes.selected:
        q = classify_outcome_quality(
            report_id=r.report_id,
            event=r.event,
            stage=r.stage,
            count=r.count,
            settles_on=r.settles_on,
            norm_definition=r.norm_measurement_definition,
            as_of=audit.as_of,
        )
        flags.append({"report_id": r.report_id, "delivery_id": r.delivery_id, "event": r.event, **q})
        all_warnings.extend(q["quality_warnings"])  # type: ignore[arg-type]

    ds_summary: dict[str, Any] | None = None
    if params.include_dataset_quality_report:
        cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
        dq = build_data_quality_report(cache_dir=cfg.cache_dir, dataset_dir=cfg.dataset_dir)
        ds_summary = dq.model_dump(mode="json")

    return ValidateMetricQualityOutput(
        case_id=audit.case_id,
        quality_flags=flags,
        dataset_quality_summary=ds_summary,
        source_ids=dedupe_source_ids(audit.case_id, [r.report_id for r in audit.outcomes.selected]),
        warnings=all_warnings,
    )


@registered_tool(
    name="aggregate_valid_metrics",
    category="report",
    description="Aggregate confirmed, poolable primary and secondary metrics per (scope_id, ad_id), blocking not_poolable groups.",
    input_schema=CaseToolInput,
    output_schema=AggregateValidMetricsOutput,
)
def aggregate_valid_metrics(params: CaseToolInput) -> AggregateValidMetricsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    summaries = dump_models(pkg.variant_scope_summaries)
    blocked = [s for s in summaries if s["poolability_status"] == "not_poolable"]
    return AggregateValidMetricsOutput(
        case_id=pkg.case_id,
        variant_summaries=summaries,
        blocked_pairs=blocked,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [d.delivery_id for d in pkg.deliveries],
            [d.target_outcome.report_id for d in pkg.deliveries if d.target_outcome],
            [d.target_secondary.report_id for d in pkg.deliveries if d.target_secondary],
        ),
    )
