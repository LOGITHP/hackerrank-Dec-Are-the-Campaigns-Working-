"""Structured EvidenceManager collecting citations, analytics, creative evidence, and Decision builders."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

from data_foundation.models import CaseEvidencePackage
from src.analytics import PerformanceSummary
from src.config import load_env_files
from src.data.canonical_models import Allocation, EvidenceRecord, _decimal_to_json_number
from src.decision.validator import extract_forbidden_temporal_source_ids
from src.llm.retry_handler import redact_secrets

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_REASONING_BLOCK_RE = re.compile(r"<reasoning>.*?</reasoning>", flags=re.IGNORECASE | re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")


def _active_secrets() -> tuple[str, ...]:
    load_env_files()
    return tuple(
        val.strip()
        for key in (
            "NVIDIA_API_KEY",
            "GEMINI_API_KEY",
            "GEMINI_API_KEY1",
            "GEMINI_API_KEY2",
            "GEMINI_API_KEY3",
            "GOOGLE_API_KEY",
            "OPENAI_API_KEY",
        )
        if (val := os.environ.get(key, "")).strip()
    )


def sanitize_text(
    text: Any,
    *,
    single_line: bool = False,
    secrets: tuple[str, ...] | None = None,
) -> str:
    """Strip hidden chain-of-thought tags and redact API secrets from any string."""
    if text is None:
        return ""
    raw = str(text)
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    cleaned = _REASONING_BLOCK_RE.sub("", cleaned)

    resolved_secrets = _active_secrets() if secrets is None else secrets
    cleaned = redact_secrets(cleaned, secrets=resolved_secrets)
    if single_line:
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    else:
        cleaned = cleaned.strip()
    return cleaned


def sanitize_payload(value: Any, *, secrets: tuple[str, ...] | None = None) -> Any:
    """Recursively sanitize dictionaries/lists so CoT tags and secrets never leak."""
    resolved_secrets = _active_secrets() if secrets is None else secrets
    if isinstance(value, str):
        return sanitize_text(value, single_line=False, secrets=resolved_secrets)
    if isinstance(value, dict):
        return {
            str(k): sanitize_payload(v, secrets=resolved_secrets)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_payload(item, secrets=resolved_secrets) for item in value]
    return value


class EvidenceManager:
    """Collects verified tool provenance, evidence citations, creative evidence, and output payloads."""

    def __init__(self, *, case_id: str) -> None:
        self.case_id = case_id
        self.tool_calls: list[dict[str, Any]] = []
        self.evidence_references: list[str] = []
        self._seen_refs: set[str] = set()
        self._records: list[EvidenceRecord] = []
        self._seen_record_keys: set[tuple[str, str]] = set()
        self.creative_recommendations: list[dict[str, Any]] = []

    def add_source_ids(self, source_ids: Iterable[str]) -> None:
        """Register deduplicated provenance source_ids in deterministic order."""
        for sid in source_ids:
            if not isinstance(sid, str):
                continue
            cleaned = sanitize_text(sid, single_line=True)
            if cleaned and cleaned not in self._seen_refs:
                self._seen_refs.add(cleaned)
                self.evidence_references.append(cleaned)

    def register_tool_call(
        self,
        *,
        tool_name: str,
        category: str,
        status: str,
        duration_ms: float,
        source_ids: Sequence[str] = (),
        summary: str = "",
        error: str | None = None,
    ) -> dict[str, Any]:
        """Record a sanitized tool invocation summary and update provenance citations."""
        self.add_source_ids(source_ids)
        entry: dict[str, Any] = {
            "tool_name": tool_name,
            "category": category,
            "status": status,
            "duration_ms": round(float(duration_ms), 3),
            "source_ids": list(source_ids),
            "summary": sanitize_text(summary, single_line=True),
        }
        if error:
            entry["error"] = sanitize_text(error, single_line=True)
        self.tool_calls.append(entry)
        return entry

    def add_evidence_records(
        self,
        records: Iterable[EvidenceRecord],
        *,
        forbidden_ids: set[str] | None = None,
    ) -> None:
        """Add temporally valid, deduplicated EvidenceRecords."""
        blocked = forbidden_ids or set()
        for rec in records:
            if not rec.as_of_valid or not rec.source_id.strip() or rec.source_id in blocked:
                continue
            detail = sanitize_text(rec.detail, single_line=True)
            if not detail:
                continue
            key = (rec.source_id, detail)
            if key in self._seen_record_keys:
                continue
            self._seen_record_keys.add(key)
            self._records.append(rec.model_copy(update={"detail": detail}))
            self.add_source_ids([rec.source_id])

    @staticmethod
    def build_decision_metrics(
        pkg: CaseEvidencePackage,
        performance: PerformanceSummary,
    ) -> list[dict[str, Any]]:
        """Build exact output.csv decision_metrics_json items from verified PerformanceSummary."""
        metrics_rows: list[dict[str, Any]] = []
        limit_num = _decimal_to_json_number(pkg.request.secondary_limit_pct)

        for v in performance.variant_metrics:
            if not v.eligible_scope:
                continue
            p_val: int | float | None = None
            if v.primary_status == "confirmed" and v.primary_metric_value is not None:
                p_val = _decimal_to_json_number(v.primary_metric_value)

            s_val: int | float | None = None
            s_meets: bool | None = None
            if v.secondary_status == "confirmed" and v.secondary_rate_pct is not None:
                s_val = _decimal_to_json_number(v.secondary_rate_pct)
                s_meets = bool(v.secondary_meets_limit)

            row: dict[str, Any] = {
                "ad_variant_id": v.ad_id,
                "scope": {"scope_id": v.scope_id},
                "primary": {
                    "name": v.primary_metric_name,
                    "value": p_val,
                    "unit": v.primary_metric_unit,
                    "status": v.primary_status,
                },
                "secondary": {
                    "name": v.secondary_metric_name,
                    "value": s_val,
                    "unit": "percent",
                    "status": v.secondary_status,
                    "operator": pkg.request.secondary_operator,
                    "limit": limit_num,
                    "meets_limit": s_meets,
                },
            }
            if v.total_spend_usd is not None:
                row["spend_usd"] = _decimal_to_json_number(v.total_spend_usd)
            if v.total_qualifying_outcomes is not None:
                row["qualifying_outcomes"] = int(v.total_qualifying_outcomes)
            metrics_rows.append(row)
        return metrics_rows

    @staticmethod
    def build_comparisons(
        pkg: CaseEvidencePackage,
        performance: PerformanceSummary,
        *,
        llm_comparisons: list[dict[str, Any]] | None = None,
        forbidden_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Build analyzed and proposed A/B comparisons strictly adhering to as_of and pooling gates."""
        blocked = forbidden_ids if forbidden_ids is not None else extract_forbidden_temporal_source_ids(pkg)
        comparisons: list[dict[str, Any]] = []
        seen_analyzed_ids: set[str] = set()

        stat_by_id = {st.comparison_id: st for st in performance.ab_statistical_results}
        for ab in pkg.ab_comparisons:
            if ab.comparison_id in blocked or ab.reported_on > pkg.as_of:
                continue
            seen_analyzed_ids.add(ab.comparison_id)
            stat = stat_by_id.get(ab.comparison_id)
            varied_list = sorted({a.raw_changed_element for a in ab.arms if a.raw_changed_element})
            held_list = sorted({a.raw_held_fixed for a in ab.arms if a.raw_held_fixed})

            arm_parts: list[str] = []
            for arm in ab.arms:
                cpo_txt = f"${_decimal_to_json_number(arm.cost_per_outcome_usd)}/outcome" if arm.cost_per_outcome_usd is not None else "pending CPO"
                sec_txt = (
                    f"{_decimal_to_json_number(arm.secondary_rate_pct)}% secondary ({'pass' if arm.secondary_meets_limit else 'fail'})"
                    if arm.secondary_rate_pct is not None
                    else f"secondary {arm.secondary_status}"
                )
                arm_parts.append(
                    f"{arm.arm_id} (spend=${_decimal_to_json_number(arm.total_spend_usd or Decimal('0'))}, "
                    f"outcomes={arm.qualifying_outcomes}, {cpo_txt}, {sec_txt})"
                )

            finding = "; ".join(arm_parts)
            if stat is not None and stat.pooling_blocked:
                finding = f"Pooling blocked ({stat.pooling_reason or 'confounded'}). {finding}"
            elif stat is not None and stat.primary_rate_comparison and stat.primary_rate_comparison.rate_ratio_arm_b_over_a is not None:
                finding = f"{finding}. Rate ratio B/A={stat.primary_rate_comparison.rate_ratio_arm_b_over_a} (p={stat.primary_rate_comparison.p_value_exact_cond})."

            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": ab.comparison_id,
                    "arms": [a.arm_id for a in ab.arms],
                    "varied": varied_list or ["variant_change"],
                    "held_fixed": held_list or ["campaign_controls"],
                    "finding": sanitize_text(finding, single_line=True),
                }
            )

        fin = performance.financial_evaluation
        slot = fin.recommended_test_slot or (fin.test_slot_evaluations[0] if fin.test_slot_evaluations else None)

        def _ground_proposed_financials(entry: dict[str, Any]) -> dict[str, Any]:
            if slot is not None:
                if slot.total_test_cost_usd is not None:
                    entry["estimated_cost_usd"] = _decimal_to_json_number(slot.total_test_cost_usd)
                elif fin.estimated_question_test_cost_usd is not None:
                    entry["estimated_cost_usd"] = _decimal_to_json_number(fin.estimated_question_test_cost_usd)
                else:
                    entry.pop("estimated_cost_usd", None)
                entry["available_for_test_usd"] = _decimal_to_json_number(slot.available_for_test_usd)
                if slot.fits_budget is not None:
                    entry["fits_budget"] = slot.fits_budget
                elif fin.question_test_fits_budget is not None:
                    entry["fits_budget"] = fin.question_test_fits_budget
                else:
                    entry.pop("fits_budget", None)
                if slot.fits_deadline is not None:
                    entry["fits_deadline"] = slot.fits_deadline
                else:
                    entry.pop("fits_deadline", None)
            elif fin.estimated_question_test_cost_usd is not None:
                entry["estimated_cost_usd"] = _decimal_to_json_number(fin.estimated_question_test_cost_usd)
                entry["available_for_test_usd"] = _decimal_to_json_number(fin.available_for_test_usd)
                if fin.question_test_fits_budget is not None:
                    entry["fits_budget"] = fin.question_test_fits_budget
                else:
                    entry.pop("fits_budget", None)
                entry.pop("fits_deadline", None)
            else:
                for ungrounded_key in (
                    "estimated_cost_usd",
                    "available_for_test_usd",
                    "fits_budget",
                    "fits_deadline",
                ):
                    entry.pop(ungrounded_key, None)
            return entry

        # Merge valid proposed tests from LLM or deterministic test slot evaluations
        has_proposed = False
        for item in llm_comparisons or []:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status") or "").strip().lower()
            cid = item.get("comparison_id")
            if cid is not None and str(cid) in blocked:
                continue
            if status == "analyzed" and isinstance(cid, str) and cid in seen_analyzed_ids:
                continue
            if status == "proposed":
                has_proposed = True
                cleaned = sanitize_payload(dict(item))
                cleaned["comparison_id"] = None
                cleaned.setdefault("arms", ["control", "treatment"])
                cleaned.setdefault("varied", ["tested_element"])
                cleaned.setdefault("held_fixed", ["audience", "placement", "offer"])
                cleaned.setdefault(
                    "decision_rule",
                    f"Adopt treatment only if primary metric improves and {pkg.request.secondary_metric} remains {pkg.request.secondary_operator} {pkg.request.secondary_limit_pct}%.",
                )
                comparisons.append(_ground_proposed_financials(cleaned))

        if not has_proposed and (pkg.instructions.requests_ab_proposal or fin.test_slot_evaluations):
            proposed_entry: dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["Current baseline", "Proposed single-factor variant"],
                "varied": ["single_creative_or_copy_element"],
                "held_fixed": ["audience", "placement", "offer", "equal_arm_spend"],
                "decision_rule": (
                    f"Switch only if primary objective ({pkg.request.objective}) improves and "
                    f"{pkg.request.secondary_metric} stays {pkg.request.secondary_operator} "
                    f"{_decimal_to_json_number(pkg.request.secondary_limit_pct)}% after settlement."
                ),
            }
            comparisons.append(_ground_proposed_financials(proposed_entry))

        return comparisons

    @staticmethod
    def build_creative_recommendations(
        pkg: CaseEvidencePackage,
        *,
        creative_evidence: dict[str, Any] | None = None,
        llm_recs: list[dict[str, Any]] | None = None,
        forbidden_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble grounded creative_recommendations_json entries without future leaks or overclaiming."""
        blocked = forbidden_ids if forbidden_ids is not None else extract_forbidden_temporal_source_ids(pkg)
        allowed_ids: set[str] = {pkg.case_id, pkg.request.campaign_id}
        if pkg.campaign_brief and pkg.campaign_brief.brief_file:
            allowed_ids.add(pkg.campaign_brief.brief_file)
        for sc in pkg.eligible_scopes:
            allowed_ids.add(sc.scope_id)
        for ad in pkg.campaign_ads:
            allowed_ids.add(ad.ad_id)
        ad_default_source: dict[str, str] = {}
        for d in (*pkg.deliveries, *pkg.peer_deliveries):
            for cand_id in (d.delivery_id, d.ad_id, d.scope_id):
                if cand_id not in blocked:
                    allowed_ids.add(cand_id)
            if d.ad_id not in ad_default_source and d.ad_id not in blocked:
                ad_default_source[d.ad_id] = d.ad_id
            for rep in (d.target_outcome, d.target_secondary, *d.funnel_snapshots):
                if rep is not None and rep.report_id not in blocked:
                    allowed_ids.add(rep.report_id)
            for seg in d.video_segments:
                if seg.segment_report_id not in blocked:
                    allowed_ids.add(seg.segment_report_id)
                    ad_default_source.setdefault(d.ad_id, seg.segment_report_id)
        for ab in pkg.ab_comparisons:
            if ab.comparison_id not in blocked:
                allowed_ids.add(ab.comparison_id)
        if creative_evidence:
            for rec in creative_evidence.get("evidence_records", []):
                if isinstance(rec, dict):
                    rsid = str(rec.get("source_id") or "").strip()
                    if rsid and rsid not in blocked:
                        allowed_ids.add(rsid)
            for rec in creative_evidence.get("creative_recommendations", []):
                if isinstance(rec, dict):
                    rsid = str(rec.get("source_id") or "").strip()
                    vad = str(rec.get("ad_variant_id") or "").strip()
                    if rsid and rsid not in blocked:
                        allowed_ids.add(rsid)
                        if vad:
                            ad_default_source.setdefault(vad, rsid)
        allowed_ids -= blocked

        recs: list[dict[str, Any]] = []
        for item in llm_recs or []:
            if not isinstance(item, dict):
                continue
            sid = item.get("source_id")
            if isinstance(sid, str) and sid in blocked:
                continue
            element = sanitize_text(item.get("element") or "", single_line=True)
            change = sanitize_text(item.get("proposed_change") or "", single_line=True)
            if not element or not change:
                continue
            vad = item.get("ad_variant_id")
            vad_str = str(vad).strip() if vad is not None else ""
            cleaned_sid = sid.strip() if isinstance(sid, str) and sid.strip() else ""
            if cleaned_sid not in allowed_ids:
                cleaned_sid = (
                    ad_default_source.get(vad_str)
                    or (vad_str if vad_str in allowed_ids else "")
                    or pkg.case_id
                )
            entry: dict[str, Any] = {
                "ad_variant_id": vad,
                "element": element,
                "proposed_change": change,
                "source_id": cleaned_sid,
            }
            if item.get("reference"):
                entry["reference"] = sanitize_text(item["reference"], single_line=True)
            if item.get("reason"):
                entry["reason"] = sanitize_text(item["reason"], single_line=True)
            recs.append(entry)

        if recs:
            return recs

        wants_creative = (
            pkg.instructions.requests_new_creative_or_brief
            or pkg.instructions.requests_video_timestamp_edit
            or pkg.instructions.requests_ab_proposal
        )
        if not wants_creative:
            return []

        # Grounded fallback using verified video segments or creative evidence
        for d in pkg.deliveries:
            if not d.video_segments:
                continue
            best_seg = max(
                (s for s in d.video_segments if s.segment_report_id not in blocked),
                key=lambda s: (s.cta_clicks_per_100_playbacks or Decimal("0"), s.cta_clicks or 0),
                default=None,
            )
            if best_seg is not None:
                recs.append(
                    {
                        "ad_variant_id": d.ad_id,
                        "element": "video opening / CTA placement",
                        "reference": best_seg.timestamp_label,
                        "proposed_change": f"Test featuring the {best_seg.timestamp_label} segment hook/CTA earlier.",
                        "reason": (
                            f"Segment {best_seg.timestamp_label} recorded {best_seg.cta_clicks} CTA clicks "
                            f"({best_seg.cta_clicks_per_100_playbacks} per 100 playbacks); isolate in a controlled test."
                        ),
                        "source_id": best_seg.segment_report_id,
                    }
                )
                return recs

        if creative_evidence:
            for item in creative_evidence.get("creative_recommendations", []):
                if not isinstance(item, dict):
                    continue
                sid = item.get("source_id")
                if isinstance(sid, str) and sid in blocked:
                    continue
                ad_id = item.get("ad_variant_id")
                recs.append(
                    {
                        "ad_variant_id": ad_id,
                        "element": "creative visual hierarchy and CTA",
                        "proposed_change": "Test clearer early brand/CTA placement in a controlled single-variable comparison.",
                        "reason": sanitize_text(item.get("disclaimer") or "Visual observations require A/B validation.", single_line=True),
                        "source_id": sid or ad_id or pkg.case_id,
                    }
                )
                break
        return recs

    def build_evidence_refs(
        self,
        pkg: CaseEvidencePackage,
        allocations: Sequence[Allocation],
        *,
        forbidden_ids: set[str] | None = None,
    ) -> list[EvidenceRecord]:
        """Collect grounded EvidenceRecords for output.csv evidence_refs_json."""
        blocked = forbidden_ids if forbidden_ids is not None else extract_forbidden_temporal_source_ids(pkg)
        collected: list[EvidenceRecord] = []
        seen: set[tuple[str, str]] = set()

        def _append(source_id: str, record_type: Any, detail: str, reported_on: str | None = None, effective_on: str | None = None) -> None:
            sid = source_id.strip()
            clean_detail = sanitize_text(detail, single_line=True)
            if not sid or not clean_detail or sid in blocked:
                return
            if reported_on and reported_on > pkg.as_of:
                return
            if effective_on and effective_on > pkg.as_of:
                return
            key = (sid, clean_detail)
            if key not in seen:
                seen.add(key)
                collected.append(
                    EvidenceRecord(
                        source_id=sid,
                        record_type=record_type,
                        detail=clean_detail,
                        as_of_valid=True,
                        reported_on=reported_on,
                        effective_on=effective_on,
                        included=True,
                    )
                )

        _append(
            pkg.case_id,
            "request",
            pkg.evidence_refs_index.get(
                pkg.case_id,
                f"Objective={pkg.request.objective}, budget=${pkg.request.budget_usd}, as_of={pkg.as_of}.",
            ),
        )

        funded_scopes = {a.scope_id for a in allocations}
        funded_pairs = {(a.scope_id, a.ad_variant_id) for a in allocations}
        for sc in pkg.eligible_scopes:
            if sc.scope_id in funded_scopes or not funded_scopes:
                _append(
                    sc.scope_id,
                    "scope",
                    pkg.evidence_refs_index.get(
                        sc.scope_id,
                        f"Eligible scope {sc.scope_id} ({sc.raw_region or sc.country}), cap=${sc.effective_scope_cap_usd}.",
                    ),
                )

        for d in pkg.deliveries:
            is_funded = (d.scope_id, d.ad_id) in funded_pairs
            if is_funded or len(pkg.deliveries) <= 12:
                _append(
                    d.delivery_id,
                    "delivery",
                    f"{d.ad_id} delivered in {d.scope_id} on {d.delivery_date}, spend=${d.spend_usd}, clicks={d.clicks}.",
                    reported_on=d.delivery_date,
                )
            if d.target_outcome is not None and d.target_outcome.report_id not in blocked:
                _append(
                    d.target_outcome.report_id,
                    "outcome_report",
                    f"Outcome {d.target_outcome.event}={d.target_outcome.count} ({d.target_outcome.status}).",
                    reported_on=d.target_outcome.reported_on,
                )
            if d.target_secondary is not None and d.target_secondary.report_id not in blocked:
                _append(
                    d.target_secondary.report_id,
                    "secondary_metric",
                    f"Secondary {d.target_secondary.metric}={d.target_secondary.rate_pct}% ({d.target_secondary.status}).",
                    reported_on=d.target_secondary.reported_on,
                )
            if d.active_ad_limit is not None and d.active_ad_limit.limit_id not in blocked:
                _append(
                    d.active_ad_limit.limit_id,
                    "ad_limit",
                    f"Ad limit for {d.ad_id} in {d.scope_id}: max_spend=${d.active_ad_limit.max_spend_usd}, reason={d.active_ad_limit.raw_reason}.",
                    reported_on=d.active_ad_limit.reported_on,
                    effective_on=d.active_ad_limit.effective_on,
                )

        for ab in pkg.ab_comparisons:
            if ab.comparison_id not in blocked and ab.reported_on <= pkg.as_of:
                _append(
                    ab.comparison_id,
                    "ab_test",
                    f"A/B test {ab.comparison_id} with {len(ab.arms)} arms ({ab.poolability_status}).",
                    reported_on=ab.reported_on,
                )

        for rec in self._records:
            _append(
                rec.source_id,
                rec.record_type,
                rec.detail,
                reported_on=rec.reported_on,
                effective_on=rec.effective_on,
            )

        return collected

    @staticmethod
    def build_concise_rationale(
        pkg: CaseEvidencePackage,
        performance: PerformanceSummary,
        allocations: Sequence[Allocation],
        *,
        llm_rationale: str | None = None,
    ) -> str:
        """Return a sanitized, single-line decision explanation citing verified results."""
        cleaned_llm = sanitize_text(llm_rationale or "", single_line=True)
        if cleaned_llm:
            return cleaned_llm
        spent = sum((a.allocation_usd for a in allocations), Decimal("0"))
        unalloc = max(Decimal("0"), pkg.request.budget_usd - spent)
        if not allocations:
            notes = "; ".join(performance.blocked_or_excluded_notes[:2])
            return sanitize_text(
                f"No eligible variant satisfied all confirmed primary, secondary, and capacity rules as of {pkg.as_of}; "
                f"leave ${unalloc} unallocated. {notes}".strip(),
                single_line=True,
            )
        legs = ", ".join(f"{a.ad_variant_id} in {a.scope_id} (${_decimal_to_json_number(a.allocation_usd)})" for a in allocations)
        return sanitize_text(
            f"Allocated ${ _decimal_to_json_number(spent) } across {legs} with ${ _decimal_to_json_number(unalloc) } "
            f"remaining unallocated based on confirmed {pkg.request.objective} and {pkg.request.secondary_metric} compliance as of {pkg.as_of}.",
            single_line=True,
        )
