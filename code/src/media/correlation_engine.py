"""Creative-to-performance correlation engine keeping subjective scores separate from outcomes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, Field

from data_foundation.models import (
    ABComparisonRecord,
    DeliveryEvidenceRecord,
    OutcomeSnapshotRecord,
    SecondarySnapshotRecord,
    VideoSegmentRecord,
)
from data_foundation.normalizer import to_decimal
from data_foundation.quality_and_pooling import outcome_authoritativeness_tier
from src.data.canonical_models import (
    ABTest,
    Delivery,
    OutcomeReport,
    SecondaryMetric,
    VideoSegmentMetric,
)
from src.media.creative_analyzer import ImageAnalysisOutput, VideoStoryboardOutput

DISCLAIMER_TEXT: Literal[
    "Creative scores are subjective model observations, not causal performance drivers."
] = "Creative scores are subjective model observations, not causal performance drivers."


class CreativeCorrelationRecord(BaseModel):
    """Links creative observations to measured outcomes while blocking causal overclaiming."""

    ad_id: str
    creative_analysis_reference: str
    performance_evidence: dict[str, Any] = Field(default_factory=dict)
    creative_features: dict[str, Any] = Field(default_factory=dict)
    video_segment_alignment: list[dict[str, Any]] = Field(default_factory=list)
    correlation_status: Literal["sufficient_data", "insufficient_data", "confounded"]
    evidence_quality: Literal["resolved", "partial", "unresolved"]
    confounding_notes: list[str] = Field(default_factory=list)
    disclaimer: Literal[
        "Creative scores are subjective model observations, not causal performance drivers."
    ] = DISCLAIMER_TEXT


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _round2_float(val: Decimal | int | float | None) -> float | None:
    if val is None:
        return None
    dec = val if isinstance(val, Decimal) else Decimal(str(val))
    return float(dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _format_ms_label(ms: int) -> str:
    sec_dec = Decimal(ms) / Decimal("1000")
    total_s = int(sec_dec)
    frac = sec_dec - Decimal(total_s)
    mm, ss = divmod(total_s, 60)
    if frac == 0:
        return f"{mm:02d}:{ss:02d}"
    frac_str = str(frac.normalize()).lstrip("0")
    return f"{mm:02d}:{ss:02d}{frac_str}"


def _extract_creative_features(
    creative: ImageAnalysisOutput | VideoStoryboardOutput,
) -> dict[str, Any]:
    if isinstance(creative, ImageAnalysisOutput):
        return {
            "feature_source": "subjective_multimodal_observation",
            "asset_type": "image",
            "asset_id": creative.asset_id,
            "model_used": creative.model_used,
            "confidence": creative.confidence,
            "message_clarity": creative.message_clarity,
            "brand_visibility": creative.brand_visible,
            "product_visibility": creative.product_visible,
            "cta_visibility": creative.cta.visible,
            "cta_text": creative.cta.text,
            "cta_placement": creative.cta.placement,
            "campaign_alignment": creative.campaign_alignment,
            "visual_quality": creative.visual_quality,
            "headline": creative.headline,
            "ocr_status": creative.ocr_status,
            "ocr_text": list(creative.ocr_text),
            "strengths": list(creative.strengths),
            "weaknesses": list(creative.weaknesses),
        }

    brand_visible_any = any(seg.brand_visible for seg in creative.storyboard)
    return {
        "feature_source": "subjective_multimodal_observation",
        "asset_type": "video",
        "asset_id": creative.asset_id,
        "model_used": creative.model_used,
        "confidence": creative.confidence,
        "duration_seconds": creative.duration_seconds,
        "hook_strength": creative.hook_strength,
        "message_clarity": creative.message_clarity,
        "brand_visibility": brand_visible_any,
        "product_visibility": creative.product_visibility,
        "cta_visibility": creative.cta_visibility,
        "cta_timestamp_seconds": creative.cta_timestamp_seconds,
        "campaign_alignment": creative.campaign_alignment,
        "transcript_status": creative.transcript_status,
        "ocr_status": creative.ocr_status,
        "ocr_overlays": list(creative.ocr_overlays),
        "creative_strengths": list(creative.creative_strengths),
        "creative_weaknesses": list(creative.creative_weaknesses),
    }


def _resolve_outcomes_by_delivery(
    outcomes: Sequence[OutcomeReport | OutcomeSnapshotRecord | Mapping[str, Any]],
    *,
    delivery_ids: set[str],
    as_of: str | None,
    success_event: str | None,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for item in outcomes:
        did = _get_attr(item, "delivery_id")
        if did not in delivery_ids:
            continue
        reported_on = _get_attr(item, "reported_on")
        if as_of is not None and isinstance(reported_on, str) and reported_on > as_of:
            continue
        stage = _get_attr(item, "stage", "outcome")
        if stage != "outcome":
            continue
        event = str(_get_attr(item, "event", ""))
        if success_event and event != success_event:
            continue
        grouped[(did, event)].append(item)

    chosen_by_delivery: dict[str, Any] = {}
    for (did, _event), candidates in sorted(grouped.items()):
        ranked = sorted(
            candidates,
            key=lambda x: (
                outcome_authoritativeness_tier(_get_attr(x, "norm_measurement_definition")),
                1 if _get_attr(x, "count") is not None else 0,
                str(_get_attr(x, "reported_on") or ""),
                str(_get_attr(x, "report_id") or ""),
            ),
        )
        chosen = ranked[-1]
        # Prefer confirmed/non-null if multiple events exist for the delivery
        if did not in chosen_by_delivery or _get_attr(chosen, "count") is not None:
            chosen_by_delivery[did] = chosen
    return chosen_by_delivery


def _resolve_secondary_by_delivery(
    secondary_metrics: Sequence[SecondaryMetric | SecondarySnapshotRecord | Mapping[str, Any]],
    *,
    delivery_ids: set[str],
    as_of: str | None,
    target_metric: str | None,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for item in secondary_metrics:
        did = _get_attr(item, "delivery_id")
        if did not in delivery_ids:
            continue
        reported_on = _get_attr(item, "reported_on")
        if as_of is not None and isinstance(reported_on, str) and reported_on > as_of:
            continue
        metric = str(_get_attr(item, "metric", ""))
        if target_metric and metric != target_metric:
            continue
        grouped[(did, metric)].append(item)

    chosen_by_delivery: dict[str, Any] = {}
    for (did, _metric), candidates in sorted(grouped.items()):
        ranked = sorted(
            candidates,
            key=lambda x: (
                str(_get_attr(x, "reported_on") or ""),
                1 if _get_attr(x, "numerator") is not None else 0,
                str(_get_attr(x, "report_id") or ""),
            ),
        )
        chosen_by_delivery[did] = ranked[-1]
    return chosen_by_delivery


def _arm_matches_target(
    arm: Any,
    *,
    ad_id: str,
    delivery_ids: set[str],
) -> bool:
    raw_del_ids = _get_attr(arm, "delivery_ids")
    arm_dels: set[str] = (
        {str(x) for x in raw_del_ids if x}
        if isinstance(raw_del_ids, (Sequence, set, frozenset))
        and not isinstance(raw_del_ids, (str, bytes))
        else set()
    )
    single_del = _get_attr(arm, "delivery_id")
    if single_del:
        arm_dels.add(str(single_del))

    if delivery_ids and (arm_dels & delivery_ids):
        return True

    raw_ad_ids = _get_attr(arm, "ad_ids")
    arm_ads: set[str] = (
        {str(x) for x in raw_ad_ids if x}
        if isinstance(raw_ad_ids, (Sequence, set, frozenset))
        and not isinstance(raw_ad_ids, (str, bytes))
        else set()
    )
    single_ad = _get_attr(arm, "ad_id")
    if single_ad:
        arm_ads.add(str(single_ad))

    return bool(ad_id and (ad_id in arm_ads))


def _align_video_segments(
    creative: VideoStoryboardOutput,
    raw_segments: Sequence[VideoSegmentMetric | VideoSegmentRecord | Mapping[str, Any]],
    *,
    delivery_ids: set[str],
    as_of: str | None,
) -> list[dict[str, Any]]:
    filtered: list[Any] = []
    for seg in raw_segments:
        did = _get_attr(seg, "delivery_id")
        if did not in delivery_ids:
            continue
        reported_on = _get_attr(seg, "reported_on")
        if as_of is not None and isinstance(reported_on, str) and reported_on > as_of:
            continue
        filtered.append(seg)

    filtered.sort(
        key=lambda s: (
            str(_get_attr(s, "delivery_id") or ""),
            int(_get_attr(s, "segment_start_ms") or 0),
            str(_get_attr(s, "segment_report_id") or ""),
        )
    )

    aligned: list[dict[str, Any]] = []
    for seg in filtered:
        start_ms = int(_get_attr(seg, "segment_start_ms") or 0)
        end_ms = int(_get_attr(seg, "segment_end_ms") or 0)
        start_s = start_ms / 1000.0
        end_s = end_ms / 1000.0
        pb_start = int(_get_attr(seg, "playbacks_at_start") or 0)
        pb_end = int(_get_attr(seg, "playbacks_at_end") or 0)
        cta_clicks = _get_attr(seg, "cta_clicks")

        ret_dec = to_decimal(_get_attr(seg, "retention_pct"), field_name="retention_pct")
        if ret_dec is None and pb_start > 0:
            ret_dec = (Decimal(pb_end) / Decimal(pb_start)) * Decimal("100")

        dropoff_dec = (
            ((Decimal(pb_start - pb_end) / Decimal(pb_start)) * Decimal("100"))
            if pb_start > 0
            else None
        )

        cta_rate_dec = to_decimal(
            _get_attr(seg, "cta_clicks_per_100_playbacks"),
            field_name="cta_clicks_per_100_playbacks",
        )
        if cta_rate_dec is None and cta_clicks is not None and pb_start > 0:
            cta_rate_dec = (Decimal(int(cta_clicks)) / Decimal(pb_start)) * Decimal("100")

        matched_scenes: list[str] = []
        matched_overlays: list[str] = []
        for sb in creative.storyboard:
            overlaps = (sb.start_seconds < end_s and sb.end_seconds > start_s) or (
                abs(sb.start_seconds - start_s) < 1e-6 and abs(sb.end_seconds - end_s) < 1e-6
            )
            if overlaps:
                matched_scenes.append(sb.scene)
                if sb.text_overlay:
                    matched_overlays.append(sb.text_overlay)

        cta_in_segment = bool(
            creative.cta_timestamp_seconds is not None
            and start_s <= creative.cta_timestamp_seconds <= end_s
        )
        ts_label = _get_attr(seg, "timestamp_label") or (
            f"{_format_ms_label(start_ms)}-{_format_ms_label(end_ms)}"
        )

        scene_desc = ", ".join(matched_scenes) if matched_scenes else "unmatched storyboard window"
        note = (
            f"Segment {ts_label}: retention={_round2_float(ret_dec)}%, "
            f"cta_clicks={cta_clicks} overlapping scene(s) [{scene_desc}]."
        )
        aligned.append(
            {
                "segment_report_id": str(_get_attr(seg, "segment_report_id") or ""),
                "delivery_id": str(_get_attr(seg, "delivery_id") or ""),
                "start_seconds": round(start_s, 3),
                "end_seconds": round(end_s, 3),
                "timestamp_label": ts_label,
                "playbacks_at_start": pb_start,
                "playbacks_at_end": pb_end,
                "retention_pct": _round2_float(ret_dec),
                "dropoff_pct": _round2_float(dropoff_dec),
                "cta_clicks": cta_clicks,
                "cta_clicks_per_100_playbacks": _round2_float(cta_rate_dec),
                "cta_in_segment": cta_in_segment,
                "matched_storyboard_scenes": matched_scenes,
                "matched_text_overlays": matched_overlays,
                "observation_note": note,
            }
        )
    return aligned


def correlate_creative_with_performance(
    creative_analysis: ImageAnalysisOutput | VideoStoryboardOutput,
    deliveries: Sequence[Delivery | DeliveryEvidenceRecord | Mapping[str, Any]],
    *,
    outcomes: Sequence[OutcomeReport | OutcomeSnapshotRecord | Mapping[str, Any]] | None = None,
    secondary_metrics: Sequence[SecondaryMetric | SecondarySnapshotRecord | Mapping[str, Any]] | None = None,
    video_segments: Sequence[VideoSegmentMetric | VideoSegmentRecord | Mapping[str, Any]] | None = None,
    primary_metric: str = "cost_per_outcome",
    secondary_metric: str | None = None,
    success_event: str | None = None,
    as_of: str | None = None,
    ab_comparisons: Sequence[ABComparisonRecord | ABTest | Mapping[str, Any]] | None = None,
    confounding_factors: Sequence[str] | None = None,
    outcome_value_usd: Decimal | None = None,
    incentive_cost_usd: Decimal | None = None,
) -> CreativeCorrelationRecord:
    """Link creative observations to measured performance without inferring causal drivers."""
    ad_id = creative_analysis.ad_id
    creative_ref = (
        f"{creative_analysis.asset_id}@{creative_analysis.model_used}"
        if creative_analysis.asset_id
        else ad_id
    )
    creative_features = _extract_creative_features(creative_analysis)

    # Filter deliveries by ad_id (when ad_id is set) and as_of cutoff
    matched_deliveries: list[Any] = []
    for d in deliveries:
        d_ad_id = str(_get_attr(d, "ad_id") or "")
        if ad_id and d_ad_id != ad_id:
            continue
        d_date = _get_attr(d, "delivery_date")
        if as_of is not None and isinstance(d_date, str) and d_date > as_of:
            continue
        matched_deliveries.append(d)

    delivery_ids = [str(_get_attr(d, "delivery_id")) for d in matched_deliveries]
    delivery_id_set = set(delivery_ids)
    scope_ids = sorted({str(_get_attr(d, "scope_id")) for d in matched_deliveries if _get_attr(d, "scope_id")})

    # Collect embedded outcomes/secondary/video_segments if DeliveryEvidenceRecord items were supplied
    all_outcomes: list[Any] = list(outcomes) if outcomes is not None else []
    all_secondary: list[Any] = list(secondary_metrics) if secondary_metrics is not None else []
    all_segments: list[Any] = list(video_segments) if video_segments is not None else []
    for d in matched_deliveries:
        if outcomes is None:
            t_out = _get_attr(d, "target_outcome")
            if t_out is not None:
                all_outcomes.append(t_out)
        if secondary_metrics is None:
            t_sec = _get_attr(d, "target_secondary")
            if t_sec is not None:
                all_secondary.append(t_sec)
        if video_segments is None:
            embedded_segs = _get_attr(d, "video_segments")
            if embedded_segs:
                all_segments.extend(embedded_segs)

    total_impr = sum(int(_get_attr(d, "impressions") or 0) for d in matched_deliveries)
    total_clicks = sum(int(_get_attr(d, "clicks") or 0) for d in matched_deliveries)
    total_spend = sum(
        (
            to_decimal(_get_attr(d, "spend_usd"), field_name="spend_usd") or Decimal("0")
            for d in matched_deliveries
        ),
        Decimal("0"),
    )
    ctr_dec = (
        (Decimal(total_clicks) / Decimal(total_impr)) * Decimal("100")
        if total_impr > 0
        else None
    )

    resolved_outcomes = _resolve_outcomes_by_delivery(
        all_outcomes,
        delivery_ids=delivery_id_set,
        as_of=as_of,
        success_event=success_event,
    )
    resolved_secondary = _resolve_secondary_by_delivery(
        all_secondary,
        delivery_ids=delivery_id_set,
        as_of=as_of,
        target_metric=secondary_metric,
    )

    # Determine confirmed vs pending vs unavailable primary outcomes (NEVER convert None to 0)
    conversions: int | None = None
    primary_metric_value: float | None = None
    primary_status: str = "unavailable"
    if matched_deliveries and len(resolved_outcomes) == len(delivery_id_set):
        counts = [_get_attr(resolved_outcomes[did], "count") for did in delivery_ids]
        statuses = [str(_get_attr(resolved_outcomes[did], "status") or "") for did in delivery_ids]
        if any(c is None or st == "pending" for c, st in zip(counts, statuses)):
            primary_status = "pending"
            conversions = None
        elif any(st == "unavailable" for st in statuses):
            primary_status = "unavailable"
            conversions = None
        else:
            conversions = sum(int(c) for c in counts if c is not None)
            primary_status = "confirmed"
            if primary_metric in {"cost_per_outcome", "cpo"}:
                if conversions > 0:
                    primary_metric_value = _round2_float(total_spend / Decimal(conversions))
            elif primary_metric == "max_confirmed_outcomes":
                primary_metric_value = float(conversions)
            elif primary_metric == "net_value" and outcome_value_usd is not None:
                unit_contrib = outcome_value_usd - (incentive_cost_usd or Decimal("0"))
                primary_metric_value = _round2_float(
                    Decimal(conversions) * unit_contrib - total_spend
                )
    elif matched_deliveries and resolved_outcomes:
        # Only a subset of deliveries have outcome rows -> pending/partial
        primary_status = "pending"

    # Determine secondary metric rate cleanly
    resolved_sec_name = secondary_metric
    secondary_value: float | None = None
    secondary_status: str = "unavailable"
    if matched_deliveries and resolved_secondary:
        if resolved_sec_name is None:
            first_sec = next(iter(resolved_secondary.values()))
            resolved_sec_name = _get_attr(first_sec, "metric")
        if len(resolved_secondary) == len(delivery_id_set):
            secs = [resolved_secondary[did] for did in delivery_ids]
            nums = [_get_attr(s, "numerator") for s in secs]
            dens = [_get_attr(s, "denominator") for s in secs]
            s_statuses = [str(_get_attr(s, "status") or "") for s in secs]
            if any(st == "pending" or n is None for n, st in zip(nums, s_statuses)):
                secondary_status = "pending"
            elif any(st == "unavailable" or d is None or int(d) <= 0 for d, st in zip(dens, s_statuses)):
                secondary_status = "unavailable"
            else:
                sum_num = sum(int(n) for n in nums if n is not None)
                sum_den = sum(int(d) for d in dens if d is not None)
                if sum_den > 0:
                    sec_rate = (Decimal(sum_num) / Decimal(sum_den)) * Decimal("100")
                    secondary_value = _round2_float(sec_rate)
                    secondary_status = "confirmed"
        else:
            secondary_status = "pending"

    # Align video segments when creative is a VideoStoryboardOutput
    aligned_segments: list[dict[str, Any]] = []
    if isinstance(creative_analysis, VideoStoryboardOutput) and all_segments:
        aligned_segments = _align_video_segments(
            creative_analysis,
            all_segments,
            delivery_ids=delivery_id_set,
            as_of=as_of,
        )

    # Confounding and evidence quality diagnostics
    confounding_notes: list[str] = []
    is_confounded = False

    if confounding_factors:
        is_confounded = True
        confounding_notes.extend(str(f) for f in confounding_factors if str(f).strip())

    if len(scope_ids) > 1:
        is_confounded = True
        confounding_notes.append(
            f"Deliveries span {len(scope_ids)} distinct scopes ({', '.join(scope_ids)}); "
            "audience/market/platform differences confound direct visual attribution."
        )

    if ab_comparisons:
        for comp in ab_comparisons:
            comp_reported_on = _get_attr(comp, "reported_on")
            if (
                as_of is not None
                and isinstance(comp_reported_on, str)
                and comp_reported_on > as_of
            ):
                continue

            raw_arms = _get_attr(comp, "arms") or []
            valid_arms = [
                arm
                for arm in raw_arms
                if not (
                    as_of is not None
                    and isinstance(_get_attr(arm, "reported_on"), str)
                    and _get_attr(arm, "reported_on") > as_of
                )
            ]
            if not any(
                _arm_matches_target(arm, ad_id=ad_id, delivery_ids=delivery_id_set)
                for arm in valid_arms
            ):
                continue

            pool_status = _get_attr(comp, "poolability_status")
            comp_id = _get_attr(comp, "comparison_id") or "ab_test"
            if pool_status == "not_poolable":
                is_confounded = True
                confounding_notes.append(
                    f"Comparison {comp_id} marked not_poolable ({_get_attr(comp, 'pooling_reason') or 'heterogeneous deliveries'})."
                )
            for arm in valid_arms:
                varied_txt = str(_get_attr(arm, "norm_changed_element") or "")
                if any(sep in varied_txt.lower() for sep in (",", " and ", ";", "+")):
                    is_confounded = True
                    confounding_notes.append(
                        f"Comparison {comp_id} varies multiple elements ({varied_txt}); cannot isolate creative effect alone."
                    )

    if not matched_deliveries:
        confounding_notes.append(f"No valid deliveries found for ad_id={ad_id!r} at cutoff.")
    elif total_impr < 50:
        confounding_notes.append(f"Low impression volume ({total_impr}) limits observational reliability.")

    if primary_status != "confirmed":
        confounding_notes.append(f"Primary outcome status is {primary_status}; conversion correlation unresolved.")
    if secondary_metric and secondary_status != "confirmed":
        confounding_notes.append(
            f"Secondary metric ({secondary_metric}) status is {secondary_status}."
        )
    if isinstance(creative_analysis, VideoStoryboardOutput):
        if creative_analysis.transcript_status == "audio_transcript_unavailable":
            confounding_notes.append("Spoken audio transcript unavailable; audio messaging cues missing.")

    confounding_notes.append(
        "Observational link only: visual creative scores reflect model judgments, not controlled causal lift."
    )
    confounding_notes = list(dict.fromkeys(confounding_notes))

    # Classify correlation_status and evidence_quality deterministically
    has_primary_confirmed = primary_status == "confirmed"
    has_secondary_ok = (secondary_metric is None) or (secondary_status == "confirmed")

    if not matched_deliveries or total_impr <= 0 or not has_primary_confirmed or total_impr < 50:
        correlation_status: Literal["sufficient_data", "insufficient_data", "confounded"] = (
            "insufficient_data"
        )
    elif is_confounded:
        correlation_status = "confounded"
    else:
        correlation_status = "sufficient_data"

    if not matched_deliveries or (not has_primary_confirmed and secondary_status != "confirmed"):
        evidence_quality: Literal["resolved", "partial", "unresolved"] = "unresolved"
    elif (
        has_primary_confirmed
        and has_secondary_ok
        and creative_analysis.confidence > 0.0
    ):
        evidence_quality = "resolved"
    else:
        evidence_quality = "partial"

    performance_evidence: dict[str, Any] = {
        "delivery_count": len(matched_deliveries),
        "delivery_ids": delivery_ids,
        "scope_ids": scope_ids,
        "impressions": total_impr,
        "clicks": total_clicks,
        "ctr_pct": _round2_float(ctr_dec),
        "spend_usd": _round2_float(total_spend),
        "conversions": conversions,
        "primary_metric": primary_metric,
        "primary_metric_value": primary_metric_value,
        "primary_metric_status": primary_status,
        "secondary_metric": resolved_sec_name,
        "secondary_metric_value": secondary_value,
        "secondary_metric_status": secondary_status,
    }

    return CreativeCorrelationRecord(
        ad_id=ad_id,
        creative_analysis_reference=creative_ref,
        performance_evidence=performance_evidence,
        creative_features=creative_features,
        video_segment_alignment=aligned_segments,
        correlation_status=correlation_status,
        evidence_quality=evidence_quality,
        confounding_notes=confounding_notes,
        disclaimer=DISCLAIMER_TEXT,
    )


def summarize_creative_correlations(
    records: Sequence[CreativeCorrelationRecord],
) -> dict[str, Any]:
    """Summarize observational creative correlation records across multiple ads."""
    return {
        "total_ads": len(records),
        "sufficient_data_ads": [
            r.ad_id for r in records if r.correlation_status == "sufficient_data"
        ],
        "confounded_ads": [r.ad_id for r in records if r.correlation_status == "confounded"],
        "insufficient_data_ads": [
            r.ad_id for r in records if r.correlation_status == "insufficient_data"
        ],
        "disclaimer": DISCLAIMER_TEXT,
    }
