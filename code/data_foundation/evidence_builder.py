"""Constructs a validated CaseEvidencePackage and canonical evidence index."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .audit import append_audit_event
from .config import AUDIT_LOG_PATH, CACHE_DIR, DATASET_DIR, NORMALIZED_DB_PATH
from .ingestion import sync_dataset
from .models import (
    ABComparisonRecord,
    ActiveAdLimitRecord,
    AdCreativeRecord,
    AuditEvent,
    CampaignBrief,
    CaseEvidencePackage,
    DeliveryEvidenceRecord,
    QuestionInstructions,
    RequestRecord,
    ResolvedScopeRecord,
    VariantScopeSummary,
)
from .question_extractor import extract_question_instructions
from .resolvers import (
    load_campaign_ads,
    load_delivery_evidence_records,
    load_request_and_brief,
    resolve_ab_comparisons,
    resolve_case_scopes,
    resolve_variant_capacities_and_metrics,
)


def build_evidence_refs_index(
    *,
    request: RequestRecord,
    eligible_scopes: list[ResolvedScopeRecord],
    ineligible_scopes: list[ResolvedScopeRecord],
    peer_scopes: list[ResolvedScopeRecord],
    deliveries: list[DeliveryEvidenceRecord],
    peer_deliveries: list[DeliveryEvidenceRecord],
    ab_comparisons: list[ABComparisonRecord],
    campaign_ads: list[AdCreativeRecord],
) -> dict[str, str]:
    """Build deterministic source_id -> concise factual summary lookup."""
    index: dict[str, str] = {
        request.case_id: (
            f"Request {request.case_id} ({request.campaign_id}) as_of={request.as_of}, "
            f"deadline={request.decision_deadline}, budget=${request.budget_usd}, objective={request.objective}."
        )
    }

    for sc in [*eligible_scopes, *ineligible_scopes, *peer_scopes]:
        index[sc.scope_id] = (
            f"{sc.norm_region or sc.country} {sc.platform} ({sc.channel}) | "
            f"eligible={sc.eligible} | max_spend=${sc.scope_max_spend_usd}."
        )

    for ad in campaign_ads:
        index[ad.ad_id] = (
            f"{ad.norm_brand} ({ad.ad_source}) | cta={ad.norm_cta} | media_status={ad.media_status} "
            f"({len(ad.media_assets)} assets)."
        )

    for d in [*deliveries, *peer_deliveries]:
        index[d.delivery_id] = (
            f"{d.ad_id} in {d.scope_id} on {d.delivery_date}: spend=${d.spend_usd}, "
            f"impr={d.impressions}, clicks={d.clicks}."
        )
        if d.target_outcome:
            index[d.target_outcome.report_id] = (
                f"{d.target_outcome.event}={d.target_outcome.count} "
                f"({d.target_outcome.status}, reported {d.target_outcome.reported_on})."
            )
        for snap in [*d.funnel_snapshots, *d.other_outcome_snapshots]:
            index[snap.report_id] = (
                f"{snap.stage}:{snap.event}={snap.count} ({snap.status}, reported {snap.reported_on})."
            )
        if d.target_secondary:
            index[d.target_secondary.report_id] = (
                f"{d.target_secondary.metric}: {d.target_secondary.numerator}/{d.target_secondary.denominator} "
                f"({d.target_secondary.rate_pct}%, {d.target_secondary.status}, reported {d.target_secondary.reported_on})."
            )
        for snap in d.other_secondary_snapshots:
            index[snap.report_id] = (
                f"{snap.metric}: {snap.numerator}/{snap.denominator} ({snap.status}, reported {snap.reported_on})."
            )
        if d.active_ad_limit:
            index[d.active_ad_limit.limit_id] = (
                f"Active limit on ({d.active_ad_limit.scope_id}, {d.active_ad_limit.ad_id}): "
                f"max=${d.active_ad_limit.max_spend_usd}, effective={d.active_ad_limit.effective_on}."
            )
        for up in d.upcoming_ad_limits:
            index[up.limit_id] = (
                f"Upcoming limit (not yet effective at {request.as_of}): effective={up.effective_on}, "
                f"max=${up.max_spend_usd}."
            )
        for seg in d.video_segments:
            index[seg.segment_report_id] = (
                f"{d.delivery_id} {seg.timestamp_label}: start={seg.playbacks_at_start}, "
                f"end={seg.playbacks_at_end}, cta_clicks={seg.cta_clicks}."
            )

    for comp in ab_comparisons:
        index[comp.comparison_id] = (
            f"A/B {comp.comparison_id} (reported {comp.reported_on}, poolability={comp.poolability_status})."
        )
    return index


def assemble_case_evidence_package(
    *,
    case_id: str,
    sync_status: str,
    request: RequestRecord,
    campaign_brief: CampaignBrief,
    instructions: QuestionInstructions,
    eligible_scopes: list[ResolvedScopeRecord],
    ineligible_scopes: list[ResolvedScopeRecord],
    peer_scopes: list[ResolvedScopeRecord],
    deliveries: list[DeliveryEvidenceRecord],
    variant_scope_summaries: list[VariantScopeSummary],
    ab_comparisons: list[ABComparisonRecord],
    peer_deliveries: list[DeliveryEvidenceRecord],
    campaign_ads: list[AdCreativeRecord],
    audit_trail: list[AuditEvent],
) -> CaseEvidencePackage:
    """Assemble and validate the final CaseEvidencePackage model."""
    evidence_index = build_evidence_refs_index(
        request=request,
        eligible_scopes=eligible_scopes,
        ineligible_scopes=ineligible_scopes,
        peer_scopes=peer_scopes,
        deliveries=deliveries,
        peer_deliveries=peer_deliveries,
        ab_comparisons=ab_comparisons,
        campaign_ads=campaign_ads,
    )
    return CaseEvidencePackage(
        case_id=case_id,
        as_of=request.as_of,
        sync_status=sync_status,
        request=request,
        campaign_brief=campaign_brief,
        instructions=instructions,
        eligible_scopes=eligible_scopes,
        ineligible_scopes=ineligible_scopes,
        peer_scopes=peer_scopes,
        deliveries=deliveries,
        variant_scope_summaries=variant_scope_summaries,
        ab_comparisons=ab_comparisons,
        peer_deliveries=peer_deliveries,
        campaign_ads=campaign_ads,
        evidence_refs_index=evidence_index,
        audit_trail=audit_trail,
    )


def build_case_evidence_package_direct(
    case_id: str,
    *,
    dataset_dir: Path = DATASET_DIR,
    cache_dir: Path = CACHE_DIR,
    force_sync: bool = False,
) -> CaseEvidencePackage:
    """Run incremental sync + all deterministic resolvers for one case_id."""
    sync_report = sync_dataset(dataset_dir=dataset_dir, cache_dir=cache_dir, force_rebuild=force_sync)
    db_path = cache_dir / NORMALIZED_DB_PATH.name
    conn = sqlite3.connect(db_path)
    try:
        request, brief = load_request_and_brief(conn, case_id)
        ads_by_id = load_campaign_ads(conn, request.campaign_id)
        elig_scopes, inelig_scopes, peer_scopes, scope_audits = resolve_case_scopes(conn, request)

        client_sids = [s.scope_id for s in [*elig_scopes, *inelig_scopes]]
        deliveries, del_audits = load_delivery_evidence_records(
            conn, request=request, scope_ids=client_sids, ads_by_id=ads_by_id, is_peer=False
        )
        peer_sids = [s.scope_id for s in peer_scopes]
        peer_deliveries, peer_audits = load_delivery_evidence_records(
            conn, request=request, scope_ids=peer_sids, ads_by_id=ads_by_id, is_peer=True
        )

        del_by_id = {d.delivery_id: d for d in deliveries}
        ab_comparisons, assign_methods, ab_audits = resolve_ab_comparisons(
            conn, request=request, deliveries_by_id=del_by_id
        )

        active_limits: list[ActiveAdLimitRecord] = [
            d.active_ad_limit for d in deliveries if d.active_ad_limit is not None
        ]
        instructions, instr_audits = extract_question_instructions(
            raw_question=request.raw_question,
            norm_question=request.norm_question,
            as_of=request.as_of,
            decision_deadline=request.decision_deadline,
            active_limits=active_limits,
        )

        scopes_by_id = {s.scope_id: s for s in [*elig_scopes, *inelig_scopes]}
        variant_summaries, cap_audits = resolve_variant_capacities_and_metrics(
            request=request,
            instructions=instructions,
            scopes_by_id=scopes_by_id,
            deliveries=deliveries,
            assignment_methods_by_del=assign_methods,
        )
    finally:
        conn.close()

    all_audits = [
        AuditEvent(
            stage="data_ingestion",
            severity="info",
            code=sync_report.status,
            message=f"Dataset sync status={sync_report.status} (reprocessed={len(sync_report.reprocessed_sources)}, skipped={len(sync_report.skipped_sources)}).",
        ),
        *scope_audits,
        *del_audits,
        *peer_audits,
        *ab_audits,
        *instr_audits,
        *cap_audits,
    ]
    pkg = assemble_case_evidence_package(
        case_id=case_id,
        sync_status=sync_report.status,
        request=request,
        campaign_brief=brief,
        instructions=instructions,
        eligible_scopes=elig_scopes,
        ineligible_scopes=inelig_scopes,
        peer_scopes=peer_scopes,
        deliveries=deliveries,
        variant_scope_summaries=variant_summaries,
        ab_comparisons=ab_comparisons,
        peer_deliveries=peer_deliveries,
        campaign_ads=list(ads_by_id.values()),
        audit_trail=all_audits,
    )
    append_audit_event(
        event_type="case_evidence_build",
        status="success",
        details={
            "case_id": case_id,
            "sync_status": sync_report.status,
            "eligible_scopes": len(elig_scopes),
            "deliveries": len(deliveries),
            "warnings": sum(1 for a in all_audits if a.severity == "warning"),
        },
        audit_path=cache_dir / AUDIT_LOG_PATH.name,
    )
    return pkg
