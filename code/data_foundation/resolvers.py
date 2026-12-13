"""Deterministic temporal filtering, snapshot, scope, and capacity resolvers."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any

from .models import (
    ABComparisonRecord,
    ABTestArmSummary,
    ActiveAdLimitRecord,
    AdCreativeRecord,
    AuditEvent,
    CampaignBrief,
    DeliveryEvidenceRecord,
    MediaAssetRecord,
    OutcomeSnapshotRecord,
    QuestionInstructions,
    RequestRecord,
    ResolvedScopeRecord,
    SecondarySnapshotRecord,
    VariantScopeSummary,
    VideoSegmentRecord,
)
from .normalizer import to_decimal
from .quality_and_pooling import (
    classify_outcome_quality,
    outcome_authoritativeness_tier,
    validate_delivery_pooling,
)
from .question_extractor import parse_ad_limit_reason_economics


def _round2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def load_request_and_brief(
    conn: sqlite3.Connection,
    case_id: str,
) -> tuple[RequestRecord, CampaignBrief]:
    """Load normalized request and its campaign brief from normalized.sqlite."""
    conn.row_factory = sqlite3.Row
    req_row = conn.execute("SELECT * FROM requests WHERE case_id = ?", (case_id,)).fetchone()
    if req_row is None:
        raise KeyError(f"Unknown case_id: {case_id}")

    request = RequestRecord(
        case_id=req_row["case_id"],
        dataset_split=req_row["dataset_split"],
        campaign_id=req_row["campaign_id"],
        raw_question=req_row["raw_question"],
        norm_question=req_row["norm_question"],
        as_of=req_row["as_of"],
        decision_deadline=req_row["decision_deadline"],
        budget_usd=to_decimal(req_row["budget_usd"], field_name="budget_usd") or Decimal("0"),
        objective=req_row["objective"],
        success_event=req_row["success_event"],
        outcome_value_usd=to_decimal(req_row["outcome_value_usd"], field_name="outcome_value_usd"),
        incentive_cost_usd=to_decimal(req_row["incentive_cost_usd"], field_name="incentive_cost_usd"),
        secondary_metric=req_row["secondary_metric"],
        secondary_operator=req_row["secondary_operator"],
        secondary_limit_pct=to_decimal(req_row["secondary_limit_pct"], field_name="secondary_limit_pct")
        or Decimal("0"),
    )

    brief_row = conn.execute(
        "SELECT * FROM campaign_briefs WHERE campaign_id = ?", (request.campaign_id,)
    ).fetchone()
    if brief_row is None:
        raise KeyError(f"Missing campaign brief for {request.campaign_id}")

    brief = CampaignBrief(
        campaign_id=brief_row["campaign_id"],
        brief_file=brief_row["brief_file"],
        title=brief_row["title"],
        about=brief_row["about"],
        primary_metric_text=brief_row["primary_metric_text"],
        qualifying_outcome_text=brief_row["qualifying_outcome_text"],
        total_budget_text=brief_row["total_budget_text"],
        total_budget_usd=to_decimal(brief_row["total_budget_usd"], field_name="total_budget_usd"),
        testing_allowance_text=brief_row["testing_allowance_text"],
        testing_allowance_usd=to_decimal(brief_row["testing_allowance_usd"], field_name="testing_allowance_usd"),
        decision_deadline_text=brief_row["decision_deadline_text"],
        raw_markdown=brief_row["raw_markdown"],
    )
    return request, brief


def load_campaign_ads(conn: sqlite3.Connection, campaign_id: str) -> dict[str, AdCreativeRecord]:
    """Load all normalized ads and validated carousel/single media assets for a campaign."""
    conn.row_factory = sqlite3.Row
    ad_rows = conn.execute(
        "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id", (campaign_id,)
    ).fetchall()
    media_rows = conn.execute(
        """
        SELECT m.* FROM ad_media m
        JOIN ads a ON a.ad_id = m.ad_id
        WHERE a.campaign_id = ?
        ORDER BY m.ad_id, m.carousel_index
        """,
        (campaign_id,),
    ).fetchall()

    assets_by_ad: dict[str, list[MediaAssetRecord]] = defaultdict(list)
    for m in media_rows:
        assets_by_ad[m["ad_id"]].append(
            MediaAssetRecord(
                carousel_index=m["carousel_index"],
                raw_path=m["raw_path"],
                norm_path=m["norm_path"],
                media_type=m["media_type"],
                path_safe=bool(m["path_safe"]),
                exists=bool(m["exists_on_disk"]),
                file_size_bytes=m["file_size_bytes"],
                error=m["error"],
            )
        )

    return {
        r["ad_id"]: AdCreativeRecord(
            ad_id=r["ad_id"],
            campaign_id=r["campaign_id"],
            ad_source=r["ad_source"],
            raw_brand=r["raw_brand"],
            norm_brand=r["norm_brand"],
            raw_ad_copy=r["raw_ad_copy"],
            norm_ad_copy=r["norm_ad_copy"],
            has_ad_copy=bool(r["has_ad_copy"]),
            raw_cta=r["raw_cta"],
            norm_cta=r["norm_cta"],
            has_cta=bool(r["has_cta"]),
            raw_media_path=r["raw_media_path"],
            media_status=r["media_status"],
            is_carousel=bool(r["is_carousel"]),
            media_assets=assets_by_ad.get(r["ad_id"], []),
        )
        for r in ad_rows
    }


def resolve_case_scopes(
    conn: sqlite3.Connection,
    request: RequestRecord,
) -> tuple[
    list[ResolvedScopeRecord],
    list[ResolvedScopeRecord],
    list[ResolvedScopeRecord],
    list[AuditEvent],
]:
    """Resolve client scopes (eligible/ineligible, collision flags) and campaign peer scopes."""
    conn.row_factory = sqlite3.Row
    audits: list[AuditEvent] = []

    case_rows = conn.execute(
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (request.case_id,)
    ).fetchall()

    # Detect (norm_region, platform, channel) collisions within the same case
    collision_groups: dict[tuple[str | None, str, str], list[str]] = defaultdict(list)
    for r in case_rows:
        collision_groups[(r["norm_region"], r["platform"], r["channel"])].append(r["scope_id"])

    for key, sids in collision_groups.items():
        if len(sids) > 1:
            audits.append(
                AuditEvent(
                    stage="scope_resolution",
                    severity="warning",
                    code="scope_market_collision",
                    message=(
                        f"Multiple scopes share region/platform/channel {key}: {sids}. "
                        "Always select by scope_id and eligibility rather than city name."
                    ),
                    details={"key": list(key), "scope_ids": sids},
                )
            )

    eligible_scopes: list[ResolvedScopeRecord] = []
    ineligible_scopes: list[ResolvedScopeRecord] = []
    for r in case_rows:
        key = (r["norm_region"], r["platform"], r["channel"])
        peers_in_key = [sid for sid in collision_groups[key] if sid != r["scope_id"]]
        is_elig = bool(r["eligible"] == 1)
        scope_cap = to_decimal(r["max_spend_usd"], field_name="case_scopes.max_spend_usd")
        if not is_elig:
            eff_cap = Decimal("0")
        elif scope_cap is not None:
            eff_cap = min(scope_cap, request.budget_usd)
        else:
            eff_cap = request.budget_usd
            audits.append(
                AuditEvent(
                    stage="scope_resolution",
                    severity="info",
                    code="scope_null_max_spend",
                    message=f"{r['scope_id']} is eligible with max_spend_usd=NULL; bounded by ad_limits and budget.",
                    source_id=r["scope_id"],
                )
            )

        rec = ResolvedScopeRecord(
            scope_id=r["scope_id"],
            case_id=r["case_id"],
            country=r["country"],
            raw_region=r["raw_region"],
            norm_region=r["norm_region"],
            raw_audience=r["raw_audience"],
            norm_audience=r["norm_audience"],
            platform=r["platform"],
            channel=r["channel"],
            device=r["device"],
            os=r["os"],
            raw_language=r["raw_language"],
            norm_language=r["norm_language"],
            raw_age_band=r["raw_age_band"],
            norm_age_band=r["norm_age_band"],
            eligible=is_elig,
            scope_max_spend_usd=scope_cap,
            effective_scope_cap_usd=eff_cap,
            has_market_collision=bool(peers_in_key),
            collision_scope_ids=peers_in_key,
        )
        if is_elig:
            eligible_scopes.append(rec)
        else:
            ineligible_scopes.append(rec)

    # Peer scopes linked via deliveries of peer ads in this campaign
    peer_rows = conn.execute(
        """
        SELECT DISTINCT s.*
        FROM case_scopes s
        JOIN deliveries d ON d.scope_id = s.scope_id
        JOIN ads a ON a.ad_id = d.ad_id
        WHERE s.case_id IS NULL AND a.campaign_id = ? AND a.ad_source = 'peer'
        ORDER BY s.scope_id
        """,
        (request.campaign_id,),
    ).fetchall()
    peer_scopes = [
        ResolvedScopeRecord(
            scope_id=r["scope_id"],
            case_id=None,
            country=r["country"],
            raw_region=r["raw_region"],
            norm_region=r["norm_region"],
            raw_audience=r["raw_audience"],
            norm_audience=r["norm_audience"],
            platform=r["platform"],
            channel=r["channel"],
            device=r["device"],
            os=r["os"],
            raw_language=r["raw_language"],
            norm_language=r["norm_language"],
            raw_age_band=r["raw_age_band"],
            norm_age_band=r["norm_age_band"],
            eligible=None,
            scope_max_spend_usd=None,
            effective_scope_cap_usd=None,
        )
        for r in peer_rows
    ]
    return eligible_scopes, ineligible_scopes, peer_scopes, audits


def resolve_ad_limits_for_pair(
    rows: list[sqlite3.Row],
    *,
    as_of: str,
) -> tuple[ActiveAdLimitRecord | None, list[ActiveAdLimitRecord], list[AuditEvent]]:
    """Apply reported_on <= as_of and effective_on <= as_of to ad_limits for one (scope_id, ad_id)."""
    audits: list[AuditEvent] = []
    active_candidates: list[ActiveAdLimitRecord] = []
    upcoming: list[ActiveAdLimitRecord] = []

    for r in rows:
        econ = parse_ad_limit_reason_economics(r["norm_reason"])
        max_spend = to_decimal(r["max_spend_usd"], field_name="ad_limits.max_spend_usd")
        rem_cap = r["remaining_capacity"]

        if r["reported_on"] > as_of:
            audits.append(
                AuditEvent(
                    stage="temporal_filtering",
                    severity="info",
                    code="future_ad_limit_excluded",
                    message=(
                        f"Excluded {r['limit_id']} ({r['scope_id']}, {r['ad_id']}): "
                        f"reported_on={r['reported_on']} > as_of={as_of}."
                    ),
                    source_id=r["limit_id"],
                )
            )
            continue

        if r["effective_on"] > as_of:
            rec = ActiveAdLimitRecord(
                limit_id=r["limit_id"],
                scope_id=r["scope_id"],
                ad_id=r["ad_id"],
                max_spend_usd=max_spend,
                remaining_capacity=rem_cap,
                effective_on=r["effective_on"],
                reported_on=r["reported_on"],
                raw_reason=r["raw_reason"],
                norm_reason=r["norm_reason"],
                is_effective_at_cutoff=False,
                is_indivisible_block=bool(econ["is_indivisible_block"]),
                indivisible_block_price_usd=econ["indivisible_block_price_usd"],  # type: ignore[arg-type]
                signed_contribution_per_order_usd=econ["signed_contribution_per_order_usd"],  # type: ignore[arg-type]
                capacity_status="upcoming_not_effective",
            )
            upcoming.append(rec)
            audits.append(
                AuditEvent(
                    stage="temporal_filtering",
                    severity="info",
                    code="upcoming_ad_limit_not_yet_effective",
                    message=(
                        f"{r['limit_id']} ({r['scope_id']}, {r['ad_id']}) reported_on={r['reported_on']} <= as_of={as_of} "
                        f"but effective_on={r['effective_on']} > as_of; held in upcoming_ad_limits."
                    ),
                    source_id=r["limit_id"],
                )
            )
            continue

        cap_status = "zero_cap_blocked" if (max_spend == Decimal("0") or rem_cap == 0) else "active_cap"
        active_candidates.append(
            ActiveAdLimitRecord(
                limit_id=r["limit_id"],
                scope_id=r["scope_id"],
                ad_id=r["ad_id"],
                max_spend_usd=max_spend,
                remaining_capacity=rem_cap,
                effective_on=r["effective_on"],
                reported_on=r["reported_on"],
                raw_reason=r["raw_reason"],
                norm_reason=r["norm_reason"],
                is_effective_at_cutoff=True,
                is_indivisible_block=bool(econ["is_indivisible_block"]),
                indivisible_block_price_usd=econ["indivisible_block_price_usd"],  # type: ignore[arg-type]
                signed_contribution_per_order_usd=econ["signed_contribution_per_order_usd"],  # type: ignore[arg-type]
                capacity_status=cap_status,  # type: ignore[arg-type]
            )
        )

    if not active_candidates:
        return None, upcoming, audits

    active_candidates.sort(key=lambda x: (x.effective_on, x.reported_on, x.limit_id))
    chosen = active_candidates[-1]
    if len(active_candidates) > 1:
        superseded = [x.limit_id for x in active_candidates[:-1]]
        audits.append(
            AuditEvent(
                stage="snapshot_resolution",
                severity="info",
                code="ad_limit_superseded",
                message=f"Selected active {chosen.limit_id} over prior limit(s) {superseded} as of {as_of}.",
                source_id=chosen.limit_id,
                details={"superseded_limit_ids": superseded},
            )
        )
    return chosen, upcoming, audits


def resolve_outcome_snapshots_for_delivery(
    rows: list[sqlite3.Row],
    *,
    as_of: str,
    decision_deadline: str,
) -> tuple[list[OutcomeSnapshotRecord], list[AuditEvent]]:
    """Filter by reported_on <= as_of and pick authoritative latest snapshot per event."""
    audits: list[AuditEvent] = []
    by_event: dict[str, list[sqlite3.Row]] = defaultdict(list)

    for r in rows:
        if r["reported_on"] > as_of:
            audits.append(
                AuditEvent(
                    stage="temporal_filtering",
                    severity="info",
                    code="future_outcome_excluded",
                    message=(
                        f"Excluded {r['report_id']} ({r['delivery_id']}, {r['event']}): "
                        f"reported_on={r['reported_on']} > as_of={as_of}."
                    ),
                    source_id=r["report_id"],
                )
            )
            continue
        by_event[r["event"]].append(r)

    resolved: list[OutcomeSnapshotRecord] = []
    for event, ev_rows in sorted(by_event.items()):
        ranked = sorted(
            ev_rows,
            key=lambda x: (
                outcome_authoritativeness_tier(x["norm_measurement_definition"]),
                1 if x["count"] is not None else 0,
                x["reported_on"],
                x["report_id"],
            ),
        )
        chosen = ranked[-1]
        superseded_ids = [x["report_id"] for x in ranked[:-1]]
        if superseded_ids:
            audits.append(
                AuditEvent(
                    stage="snapshot_resolution",
                    severity="info",
                    code="outcome_snapshot_resolved",
                    message=(
                        f"Selected {chosen['report_id']} (count={chosen['count']}, reported={chosen['reported_on']}) "
                        f"for ({chosen['delivery_id']}, {event}); superseded {superseded_ids}."
                    ),
                    source_id=chosen["report_id"],
                    details={"superseded_report_ids": superseded_ids},
                )
            )

        q_flags = classify_outcome_quality(
            report_id=chosen["report_id"],
            event=chosen["event"],
            stage=chosen["stage"],
            count=chosen["count"],
            settles_on=chosen["settles_on"],
            norm_definition=chosen["norm_measurement_definition"],
            as_of=as_of,
        )
        for msg in q_flags["quality_warnings"]:  # type: ignore[iterable]
            audits.append(
                AuditEvent(
                    stage="metric_quality_check",
                    severity="warning",
                    code="outcome_quality_flag",
                    message=msg,
                    source_id=chosen["report_id"],
                )
            )

        status = "confirmed" if chosen["count"] is not None else "pending"
        settles_by_ddl = (
            chosen["settles_on"] <= decision_deadline if chosen["settles_on"] is not None else None
        )
        resolved.append(
            OutcomeSnapshotRecord(
                report_id=chosen["report_id"],
                delivery_id=chosen["delivery_id"],
                event=chosen["event"],
                stage=chosen["stage"],
                count=chosen["count"],
                reported_on=chosen["reported_on"],
                settles_on=chosen["settles_on"],
                raw_measurement_definition=chosen["raw_measurement_definition"],
                norm_measurement_definition=chosen["norm_measurement_definition"],
                status=status,
                settles_by_deadline=settles_by_ddl,
                is_placeholder=bool(q_flags["is_placeholder"]),
                is_partial_export=bool(q_flags["is_partial_export"]),
                is_provisional_unreconciled=bool(q_flags["is_provisional_unreconciled"]),
                is_reconciled=bool(q_flags["is_reconciled"]),
                quality_warnings=list(q_flags["quality_warnings"]),  # type: ignore[arg-type]
                superseded_report_ids=superseded_ids,
            )
        )
    return resolved, audits


def _check_secondary_limit(
    numerator: int | None,
    denominator: int | None,
    operator: str,
    limit_pct: Decimal,
) -> tuple[Decimal | None, bool | None, str]:
    """Compute exact rate check and 2-decimal display rate_pct."""
    if numerator is None:
        return None, None, "pending"
    if denominator is None or denominator == 0:
        return None, None, "unavailable"
    exact_pct = (Decimal(numerator) / Decimal(denominator)) * Decimal("100")
    display_pct = _round2(exact_pct)
    if operator == "<=":
        meets = exact_pct <= limit_pct
    else:
        meets = exact_pct >= limit_pct
    return display_pct, meets, "confirmed"


def resolve_secondary_snapshots_for_delivery(
    rows: list[sqlite3.Row],
    *,
    as_of: str,
    decision_deadline: str,
    target_metric: str,
    operator: str,
    limit_pct: Decimal,
) -> tuple[list[SecondarySnapshotRecord], list[AuditEvent]]:
    """Filter secondary_reports by reported_on <= as_of and resolve latest per metric."""
    audits: list[AuditEvent] = []
    by_metric: dict[str, list[sqlite3.Row]] = defaultdict(list)

    for r in rows:
        if r["reported_on"] > as_of:
            audits.append(
                AuditEvent(
                    stage="temporal_filtering",
                    severity="info",
                    code="future_secondary_excluded",
                    message=(
                        f"Excluded {r['report_id']} ({r['delivery_id']}, {r['metric']}): "
                        f"reported_on={r['reported_on']} > as_of={as_of}."
                    ),
                    source_id=r["report_id"],
                )
            )
            continue
        by_metric[r["metric"]].append(r)

    resolved: list[SecondarySnapshotRecord] = []
    for metric, m_rows in sorted(by_metric.items()):
        ranked = sorted(
            m_rows,
            key=lambda x: (
                x["reported_on"],
                1 if x["numerator"] is not None else 0,
                x["report_id"],
            ),
        )
        chosen = ranked[-1]
        superseded_ids = [x["report_id"] for x in ranked[:-1]]
        if superseded_ids:
            audits.append(
                AuditEvent(
                    stage="snapshot_resolution",
                    severity="info",
                    code="secondary_snapshot_resolved",
                    message=(
                        f"Selected {chosen['report_id']} (num={chosen['numerator']}, denom={chosen['denominator']}) "
                        f"for ({chosen['delivery_id']}, {metric}); superseded {superseded_ids}."
                    ),
                    source_id=chosen["report_id"],
                    details={"superseded_report_ids": superseded_ids},
                )
            )

        is_target = metric == target_metric
        rate_pct, meets, status = _check_secondary_limit(
            chosen["numerator"],
            chosen["denominator"],
            operator,
            limit_pct,
        )
        if not is_target:
            meets = None
        settles_by_ddl = (
            chosen["settles_on"] <= decision_deadline if chosen["settles_on"] is not None else None
        )
        resolved.append(
            SecondarySnapshotRecord(
                report_id=chosen["report_id"],
                delivery_id=chosen["delivery_id"],
                metric=metric,
                numerator=chosen["numerator"],
                denominator=chosen["denominator"],
                rate_pct=rate_pct,
                window_days=chosen["window_days"],
                reported_on=chosen["reported_on"],
                settles_on=chosen["settles_on"],
                status=status,  # type: ignore[arg-type]
                meets_limit=meets,
                settles_by_deadline=settles_by_ddl,
                superseded_report_ids=superseded_ids,
            )
        )
    return resolved, audits


def load_delivery_evidence_records(
    conn: sqlite3.Connection,
    *,
    request: RequestRecord,
    scope_ids: list[str],
    ads_by_id: dict[str, AdCreativeRecord],
    is_peer: bool = False,
) -> tuple[list[DeliveryEvidenceRecord], list[AuditEvent]]:
    """Load deliveries for scope_ids and attach resolved outcomes, secondary, limits, and video segments."""
    if not scope_ids:
        return [], []
    conn.row_factory = sqlite3.Row
    audits: list[AuditEvent] = []

    placeholders = ",".join("?" for _ in scope_ids)
    del_rows = conn.execute(
        f"SELECT * FROM deliveries WHERE scope_id IN ({placeholders}) ORDER BY delivery_id",
        scope_ids,
    ).fetchall()

    valid_dels = []
    for d in del_rows:
        if d["delivery_date"] > request.as_of:
            audits.append(
                AuditEvent(
                    stage="temporal_filtering",
                    severity="info",
                    code="future_delivery_excluded",
                    message=f"Excluded {d['delivery_id']}: delivery_date={d['delivery_date']} > as_of={request.as_of}.",
                    source_id=d["delivery_id"],
                )
            )
            continue
        valid_dels.append(d)

    if not valid_dels:
        return [], audits

    del_ids = [d["delivery_id"] for d in valid_dels]
    d_ph = ",".join("?" for _ in del_ids)

    out_by_del: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for o in conn.execute(f"SELECT * FROM outcome_reports WHERE delivery_id IN ({d_ph})", del_ids):
        out_by_del[o["delivery_id"]].append(o)

    sec_by_del: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for s in conn.execute(f"SELECT * FROM secondary_reports WHERE delivery_id IN ({d_ph})", del_ids):
        sec_by_del[s["delivery_id"]].append(s)

    vsm_by_del: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for v in conn.execute(
        f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({d_ph}) ORDER BY segment_start_ms",
        del_ids,
    ):
        vsm_by_del[v["delivery_id"]].append(v)

    lim_by_sa: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
    if not is_peer:
        for l in conn.execute(f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders})", scope_ids):
            lim_by_sa[(l["scope_id"], l["ad_id"])].append(l)

    records: list[DeliveryEvidenceRecord] = []
    for d in valid_dels:
        did = d["delivery_id"]
        ad = ads_by_id[d["ad_id"]]

        out_snaps, out_audits = resolve_outcome_snapshots_for_delivery(
            out_by_del[did], as_of=request.as_of, decision_deadline=request.decision_deadline
        )
        audits.extend(out_audits)

        target_outcome: OutcomeSnapshotRecord | None = None
        funnel_snaps: list[OutcomeSnapshotRecord] = []
        other_outcomes: list[OutcomeSnapshotRecord] = []
        for snap in out_snaps:
            if snap.stage == "outcome" and snap.event == request.success_event:
                target_outcome = snap
            elif snap.stage == "funnel":
                funnel_snaps.append(snap)
            else:
                other_outcomes.append(snap)

        sec_snaps, sec_audits = resolve_secondary_snapshots_for_delivery(
            sec_by_del[did],
            as_of=request.as_of,
            decision_deadline=request.decision_deadline,
            target_metric=request.secondary_metric,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
        )
        audits.extend(sec_audits)

        target_sec = next((s for s in sec_snaps if s.metric == request.secondary_metric), None)
        other_secs = [s for s in sec_snaps if s.metric != request.secondary_metric]

        vsm_list: list[VideoSegmentRecord] = []
        for v in vsm_by_del[did]:
            if v["reported_on"] > request.as_of:
                audits.append(
                    AuditEvent(
                        stage="temporal_filtering",
                        severity="info",
                        code="future_video_segment_excluded",
                        message=f"Excluded {v['segment_report_id']}: reported_on={v['reported_on']} > as_of={request.as_of}.",
                        source_id=v["segment_report_id"],
                    )
                )
                continue
            start_s = Decimal(v["segment_start_ms"]) / Decimal("1000")
            end_s = Decimal(v["segment_end_ms"]) / Decimal("1000")
            pb_start = v["playbacks_at_start"]
            pb_end = v["playbacks_at_end"]
            cta = v["cta_clicks"]
            cta_rate = (
                _round2((Decimal(cta) / Decimal(pb_start)) * Decimal("100"))
                if (cta is not None and pb_start > 0)
                else None
            )
            ret_pct = _round2((Decimal(pb_end) / Decimal(pb_start)) * Decimal("100")) if pb_start > 0 else None

            def _fmt_sec(sec_dec: Decimal) -> str:
                total_s = int(sec_dec)
                frac = sec_dec - Decimal(total_s)
                mm, ss = divmod(total_s, 60)
                if frac == 0:
                    return f"{mm:02d}:{ss:02d}"
                frac_str = str(frac.normalize()).lstrip("0")
                return f"{mm:02d}:{ss:02d}{frac_str}"

            vsm_list.append(
                VideoSegmentRecord(
                    segment_report_id=v["segment_report_id"],
                    delivery_id=did,
                    segment_start_ms=v["segment_start_ms"],
                    segment_end_ms=v["segment_end_ms"],
                    timestamp_label=f"{_fmt_sec(start_s)}-{_fmt_sec(end_s)}",
                    playbacks_at_start=pb_start,
                    playbacks_at_end=pb_end,
                    cta_clicks=cta,
                    cta_clicks_per_100_playbacks=cta_rate,
                    retention_pct=ret_pct,
                    reported_on=v["reported_on"],
                )
            )

        active_lim, upcoming_lims, lim_audits = resolve_ad_limits_for_pair(
            lim_by_sa.get((d["scope_id"], d["ad_id"]), []), as_of=request.as_of
        )
        audits.extend(lim_audits)

        spend = to_decimal(d["spend_usd"], field_name="spend_usd") or Decimal("0")
        impr = d["impressions"]
        clicks = d["clicks"]
        ctr_pct = _round2((Decimal(clicks) / Decimal(impr)) * Decimal("100")) if impr > 0 else None

        records.append(
            DeliveryEvidenceRecord(
                delivery_id=did,
                scope_id=d["scope_id"],
                ad_id=d["ad_id"],
                delivery_date=d["delivery_date"],
                impressions=impr,
                clicks=clicks,
                interactions=d["interactions"],
                video_starts=d["video_starts"],
                ctr_pct=ctr_pct,
                spend_usd=spend,
                ad=ad,
                target_outcome=target_outcome,
                funnel_snapshots=funnel_snaps,
                other_outcome_snapshots=other_outcomes,
                target_secondary=target_sec,
                other_secondary_snapshots=other_secs,
                video_segments=vsm_list,
                active_ad_limit=active_lim,
                upcoming_ad_limits=upcoming_lims,
            )
        )
    return records, audits


def resolve_ab_comparisons(
    conn: sqlite3.Connection,
    *,
    request: RequestRecord,
    deliveries_by_id: dict[str, DeliveryEvidenceRecord],
) -> tuple[list[ABComparisonRecord], dict[str, list[str]], list[AuditEvent]]:
    """Resolve completed A/B comparisons visible by as_of with arm pooling validation."""
    if not deliveries_by_id:
        return [], {}, []
    conn.row_factory = sqlite3.Row
    audits: list[AuditEvent] = []

    d_ids = list(deliveries_by_id.keys())
    d_ph = ",".join("?" for _ in d_ids)
    ab_rows = conn.execute(
        f"SELECT * FROM ab_tests WHERE delivery_id IN ({d_ph}) ORDER BY comparison_id, arm_id, delivery_id",
        d_ids,
    ).fetchall()

    by_comp: dict[str, list[sqlite3.Row]] = defaultdict(list)
    assignment_methods_by_del: dict[str, list[str]] = defaultdict(list)
    for r in ab_rows:
        if r["reported_on"] > request.as_of:
            audits.append(
                AuditEvent(
                    stage="temporal_filtering",
                    severity="info",
                    code="future_ab_test_excluded",
                    message=f"Excluded {r['comparison_id']}: reported_on={r['reported_on']} > as_of={request.as_of}.",
                    source_id=r["comparison_id"],
                )
            )
            continue
        by_comp[r["comparison_id"]].append(r)
        assignment_methods_by_del[r["delivery_id"]].append(r["norm_assignment_method"])

    comparisons: list[ABComparisonRecord] = []
    for comp_id, rows in sorted(by_comp.items()):
        by_arm: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in rows:
            by_arm[r["arm_id"]].append(r)

        arm_summaries: list[ABTestArmSummary] = []
        comp_pool_statuses: list[str] = []
        comp_reasons: list[str] = []

        for arm_id, a_rows in sorted(by_arm.items()):
            arm_dids = [x["delivery_id"] for x in a_rows]
            arm_dels = [deliveries_by_id[did] for did in arm_dids if did in deliveries_by_id]
            pool_status, pool_reason, pool_audits = validate_delivery_pooling(
                delivery_ids=arm_dids,
                norm_assignment_methods=[x["norm_assignment_method"] for x in a_rows],
                context_label=f"{comp_id}.{arm_id}",
            )
            audits.extend(pool_audits)
            comp_pool_statuses.append(pool_status)
            if pool_reason:
                comp_reasons.append(f"{arm_id}: {pool_reason}")

            can_aggregate = pool_status in {"single_delivery", "poolable"} and len(arm_dels) == len(arm_dids)
            total_spend: Decimal | None = None
            total_outcomes: int | None = None
            outcome_status = "unavailable"
            cpo: Decimal | None = None
            sec_num: int | None = None
            sec_den: int | None = None
            sec_rate: Decimal | None = None
            sec_status = "unavailable"
            sec_meets: bool | None = None

            if can_aggregate and arm_dels:
                total_spend = sum((d.spend_usd for d in arm_dels), Decimal("0"))
                if all(d.target_outcome and d.target_outcome.status == "confirmed" for d in arm_dels):
                    total_outcomes = sum(d.target_outcome.count or 0 for d in arm_dels)  # type: ignore[union-attr]
                    outcome_status = "confirmed"
                    if total_outcomes > 0:
                        cpo = _round2(total_spend / Decimal(total_outcomes))
                elif any(d.target_outcome and d.target_outcome.status == "pending" for d in arm_dels):
                    outcome_status = "pending"

                if all(d.target_secondary and d.target_secondary.status == "confirmed" for d in arm_dels):
                    sec_num = sum(d.target_secondary.numerator or 0 for d in arm_dels)  # type: ignore[union-attr]
                    sec_den = sum(d.target_secondary.denominator or 0 for d in arm_dels)  # type: ignore[union-attr]
                    sec_rate, sec_meets, sec_status = _check_secondary_limit(
                        sec_num, sec_den, request.secondary_operator, request.secondary_limit_pct
                    )
                elif any(d.target_secondary and d.target_secondary.status == "pending" for d in arm_dels):
                    sec_status = "pending"

            arm_summaries.append(
                ABTestArmSummary(
                    arm_id=arm_id,
                    delivery_ids=arm_dids,
                    ad_ids=list(dict.fromkeys(d.ad_id for d in arm_dels)),
                    scope_ids=list(dict.fromkeys(d.scope_id for d in arm_dels)),
                    poolability_status=pool_status,
                    pooling_reason=pool_reason,
                    raw_assignment_method=a_rows[0]["raw_assignment_method"],
                    norm_assignment_method=a_rows[0]["norm_assignment_method"],
                    raw_changed_element=a_rows[0]["raw_changed_element"],
                    norm_changed_element=a_rows[0]["norm_changed_element"],
                    raw_held_fixed=a_rows[0]["raw_held_fixed"],
                    norm_held_fixed=a_rows[0]["norm_held_fixed"],
                    total_spend_usd=total_spend,
                    qualifying_outcomes=total_outcomes,
                    outcome_status=outcome_status,  # type: ignore[arg-type]
                    cost_per_outcome_usd=cpo,
                    secondary_rate_pct=sec_rate,
                    secondary_numerator=sec_num,
                    secondary_denominator=sec_den,
                    secondary_status=sec_status,  # type: ignore[arg-type]
                    secondary_meets_limit=sec_meets,
                )
            )

        if "not_poolable" in comp_pool_statuses:
            comp_pool = "not_poolable"
        elif "poolable" in comp_pool_statuses:
            comp_pool = "poolable"
        else:
            comp_pool = "single_delivery"

        comparisons.append(
            ABComparisonRecord(
                comparison_id=comp_id,
                reported_on=max(r["reported_on"] for r in rows),
                poolability_status=comp_pool,  # type: ignore[arg-type]
                pooling_reason=" | ".join(comp_reasons) if comp_reasons else None,
                arms=arm_summaries,
            )
        )
    return comparisons, assignment_methods_by_del, audits


def resolve_variant_capacities_and_metrics(
    *,
    request: RequestRecord,
    instructions: QuestionInstructions,
    scopes_by_id: dict[str, ResolvedScopeRecord],
    deliveries: list[DeliveryEvidenceRecord],
    assignment_methods_by_del: dict[str, list[str]],
) -> tuple[list[VariantScopeSummary], list[AuditEvent]]:
    """Compute per-(scope_id, ad_id) effective capacities, bookability, and Decimal metrics."""
    audits: list[AuditEvent] = []
    by_sa: dict[tuple[str, str], list[DeliveryEvidenceRecord]] = defaultdict(list)
    for d in deliveries:
        by_sa[(d.scope_id, d.ad_id)].append(d)

    summaries: list[VariantScopeSummary] = []
    for (scope_id, ad_id), group in sorted(by_sa.items()):
        scope = scopes_by_id[scope_id]
        dids = [d.delivery_id for d in group]
        methods = [m for did in dids for m in assignment_methods_by_del.get(did, [])]
        pool_status, pool_reason, pool_audits = validate_delivery_pooling(
            delivery_ids=dids,
            norm_assignment_methods=methods,
            context_label=f"({scope_id}, {ad_id})",
        )
        audits.extend(pool_audits)

        active_limit = next((d.active_ad_limit for d in group if d.active_ad_limit is not None), None)
        is_elig = bool(scope.eligible)
        non_bookable_reasons: list[str] = []

        # Deterministic cap resolution: min of non-null [budget, scope_cap, active_ad_limit_cap]
        caps: list[Decimal] = [request.budget_usd]
        if not is_elig:
            eff_cap = Decimal("0")
            non_bookable_reasons.append("scope_ineligible")
        else:
            if scope.scope_max_spend_usd is not None:
                caps.append(scope.scope_max_spend_usd)
            if active_limit is not None and active_limit.max_spend_usd is not None:
                caps.append(active_limit.max_spend_usd)
            eff_cap = min(caps)
            if eff_cap <= Decimal("0"):
                non_bookable_reasons.append("zero_spend_cap")

        rem_cap = active_limit.remaining_capacity if active_limit is not None else None
        if rem_cap == 0:
            non_bookable_reasons.append("remaining_capacity_zero")
        elif rem_cap is not None and rem_cap > 0:
            audits.append(
                AuditEvent(
                    stage="capacity_resolution",
                    severity="info",
                    code="remaining_capacity_constraint",
                    message=(
                        f"({scope_id}, {ad_id}) carries remaining_capacity={rem_cap} units "
                        f"alongside max_spend_usd={eff_cap}."
                    ),
                    source_id=active_limit.limit_id if active_limit else None,
                )
            )

        is_indivisible = bool(active_limit and active_limit.is_indivisible_block)
        indiv_price = active_limit.indivisible_block_price_usd if active_limit else None
        if is_indivisible and indiv_price is not None and eff_cap < indiv_price:
            non_bookable_reasons.append("insufficient_budget_for_indivisible_block")

        bookable = len(non_bookable_reasons) == 0

        # Deterministic metric aggregation (respecting poolability!)
        can_aggregate = pool_status in {"single_delivery", "poolable"}
        total_spend: Decimal | None = None
        total_outcomes: int | None = None
        primary_status = "unavailable"
        primary_val: Decimal | None = None
        sec_rate: Decimal | None = None
        sec_status = "unavailable"
        sec_meets: bool | None = None

        if request.objective == "cost_per_outcome":
            primary_name, primary_unit = "cost_per_outcome", "USD"
        elif request.objective == "max_confirmed_outcomes":
            primary_name, primary_unit = "max_confirmed_outcomes", "count"
        else:
            primary_name, primary_unit = "net_value", "USD"

        unit_val_used = (
            instructions.per_ad_unit_value_usd.get(ad_id)
            or instructions.signed_contribution_per_order_usd.get(ad_id)
            or request.outcome_value_usd
        )
        inc_used = request.incentive_cost_usd
        proj_outcomes: int | None = None
        proj_net_val: Decimal | None = None

        if can_aggregate:
            total_spend = sum((d.spend_usd for d in group), Decimal("0"))
            if all(d.target_outcome and d.target_outcome.status == "confirmed" for d in group):
                total_outcomes = sum(d.target_outcome.count or 0 for d in group)  # type: ignore[union-attr]
                primary_status = "confirmed"
                if request.objective == "cost_per_outcome":
                    if total_outcomes > 0:
                        primary_val = _round2(total_spend / Decimal(total_outcomes))
                    else:
                        primary_status = "unavailable"
                elif request.objective == "max_confirmed_outcomes":
                    primary_val = Decimal(total_outcomes)
                elif request.objective == "net_value" and unit_val_used is not None:
                    net_unit = unit_val_used - (inc_used or Decimal("0"))
                    primary_val = _round2(Decimal(total_outcomes) * net_unit - total_spend)

                if (
                    instructions.is_reservation_alternative_mode
                    and unit_val_used is not None
                    and total_spend > 0
                ):
                    raw_proj = (request.budget_usd * Decimal(total_outcomes)) / total_spend
                    proj_outcomes = int(raw_proj.to_integral_value(rounding=ROUND_FLOOR))
                    net_unit = unit_val_used - (inc_used or Decimal("0"))
                    proj_net_val = _round2(Decimal(proj_outcomes) * net_unit - request.budget_usd)
            elif any(d.target_outcome and d.target_outcome.status == "pending" for d in group):
                primary_status = "pending"

            if all(d.target_secondary and d.target_secondary.status == "confirmed" for d in group):
                sec_num = sum(d.target_secondary.numerator or 0 for d in group)  # type: ignore[union-attr]
                sec_den = sum(d.target_secondary.denominator or 0 for d in group)  # type: ignore[union-attr]
                sec_rate, sec_meets, sec_status = _check_secondary_limit(
                    sec_num, sec_den, request.secondary_operator, request.secondary_limit_pct
                )
            elif any(d.target_secondary and d.target_secondary.status == "pending" for d in group):
                sec_status = "pending"

        summaries.append(
            VariantScopeSummary(
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_ids=dids,
                delivery_count=len(dids),
                poolability_status=pool_status,
                pooling_reason=pool_reason,
                eligible_scope=is_elig,
                bookable=bookable,
                non_bookable_reasons=non_bookable_reasons,
                effective_max_spend_usd=eff_cap,
                is_indivisible_block=is_indivisible,
                indivisible_block_price_usd=indiv_price,
                remaining_capacity=rem_cap,
                total_spend_usd=total_spend,
                total_qualifying_outcomes=total_outcomes,
                primary_metric_name=primary_name,
                primary_metric_value=primary_val,
                primary_metric_unit=primary_unit,
                primary_status=primary_status,  # type: ignore[arg-type]
                secondary_metric_name=request.secondary_metric,
                secondary_metric_value_pct=sec_rate,
                secondary_status=sec_status,  # type: ignore[arg-type]
                secondary_meets_limit=sec_meets,
                unit_value_used_usd=unit_val_used,
                incentive_cost_used_usd=inc_used,
                projected_outcomes_at_budget=proj_outcomes,
                projected_net_value_at_budget_usd=proj_net_val,
            )
        )
    return summaries, audits
