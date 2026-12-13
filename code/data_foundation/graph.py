"""LangGraph deterministic StateGraph orchestrating the Data Foundation."""

from __future__ import annotations

import operator
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .audit import append_audit_event
from .config import AUDIT_LOG_PATH, CACHE_DIR, DATASET_DIR, NORMALIZED_DB_PATH
from .evidence_builder import assemble_case_evidence_package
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
    SyncDatasetReport,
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
from .tools import sync_data_foundation_tool


class DataFoundationState(TypedDict, total=False):
    """State passed cleanly across deterministic LangGraph data-foundation nodes."""

    case_id: str
    dataset_dir: str
    cache_dir: str
    force_sync: bool

    sync_report: SyncDatasetReport
    request: RequestRecord
    campaign_brief: CampaignBrief
    campaign_ads: dict[str, AdCreativeRecord]

    eligible_scopes: list[ResolvedScopeRecord]
    ineligible_scopes: list[ResolvedScopeRecord]
    peer_scopes: list[ResolvedScopeRecord]

    deliveries: list[DeliveryEvidenceRecord]
    peer_deliveries: list[DeliveryEvidenceRecord]

    ab_comparisons: list[ABComparisonRecord]
    assignment_methods_by_del: dict[str, list[str]]

    instructions: QuestionInstructions
    variant_scope_summaries: list[VariantScopeSummary]
    evidence_package: CaseEvidencePackage

    audit_trail: Annotated[list[AuditEvent], operator.add]


def _ensure_data_foundation_node(state: DataFoundationState) -> dict[str, object]:
    """Startup node: invoke the incremental sync_data_foundation tool."""
    result = sync_data_foundation_tool.invoke(
        {
            "dataset_dir": state.get("dataset_dir"),
            "cache_dir": state.get("cache_dir"),
            "force_rebuild": bool(state.get("force_sync", False)),
        }
    )
    report = SyncDatasetReport.model_validate(result)
    return {
        "sync_report": report,
        "audit_trail": [
            AuditEvent(
                stage="data_ingestion",
                severity="info",
                code=report.status,
                message=(
                    f"Startup tool sync_data_foundation status={report.status} "
                    f"(reprocessed={len(report.reprocessed_sources)}, skipped={len(report.skipped_sources)})."
                ),
            )
        ],
    }


def _db_conn(state: DataFoundationState) -> sqlite3.Connection:
    cache_dir = Path(state.get("cache_dir") or CACHE_DIR)
    return sqlite3.connect(cache_dir / NORMALIZED_DB_PATH.name)


def _load_request_and_brief_node(state: DataFoundationState) -> dict[str, object]:
    conn = _db_conn(state)
    try:
        request, brief = load_request_and_brief(conn, state["case_id"])
        ads_by_id = load_campaign_ads(conn, request.campaign_id)
    finally:
        conn.close()
    return {
        "request": request,
        "campaign_brief": brief,
        "campaign_ads": ads_by_id,
    }


def _resolve_scopes_node(state: DataFoundationState) -> dict[str, object]:
    conn = _db_conn(state)
    try:
        elig, inelig, peer, audits = resolve_case_scopes(conn, state["request"])
    finally:
        conn.close()
    return {
        "eligible_scopes": elig,
        "ineligible_scopes": inelig,
        "peer_scopes": peer,
        "audit_trail": audits,
    }


def _resolve_deliveries_and_snapshots_node(state: DataFoundationState) -> dict[str, object]:
    conn = _db_conn(state)
    try:
        client_sids = [s.scope_id for s in [*state["eligible_scopes"], *state["ineligible_scopes"]]]
        deliveries, del_audits = load_delivery_evidence_records(
            conn,
            request=state["request"],
            scope_ids=client_sids,
            ads_by_id=state["campaign_ads"],
            is_peer=False,
        )
        peer_sids = [s.scope_id for s in state["peer_scopes"]]
        peer_deliveries, peer_audits = load_delivery_evidence_records(
            conn,
            request=state["request"],
            scope_ids=peer_sids,
            ads_by_id=state["campaign_ads"],
            is_peer=True,
        )
    finally:
        conn.close()
    return {
        "deliveries": deliveries,
        "peer_deliveries": peer_deliveries,
        "audit_trail": [*del_audits, *peer_audits],
    }


def _validate_quality_and_pooling_node(state: DataFoundationState) -> dict[str, object]:
    conn = _db_conn(state)
    try:
        del_by_id = {d.delivery_id: d for d in state["deliveries"]}
        ab_comparisons, assign_methods, ab_audits = resolve_ab_comparisons(
            conn,
            request=state["request"],
            deliveries_by_id=del_by_id,
        )
    finally:
        conn.close()
    return {
        "ab_comparisons": ab_comparisons,
        "assignment_methods_by_del": assign_methods,
        "audit_trail": ab_audits,
    }


def _extract_instructions_node(state: DataFoundationState) -> dict[str, object]:
    request = state["request"]
    active_limits: list[ActiveAdLimitRecord] = [
        d.active_ad_limit for d in state["deliveries"] if d.active_ad_limit is not None
    ]
    instructions, audits = extract_question_instructions(
        raw_question=request.raw_question,
        norm_question=request.norm_question,
        as_of=request.as_of,
        decision_deadline=request.decision_deadline,
        active_limits=active_limits,
    )
    return {
        "instructions": instructions,
        "audit_trail": audits,
    }


def _resolve_capacities_and_metrics_node(state: DataFoundationState) -> dict[str, object]:
    scopes_by_id = {
        s.scope_id: s for s in [*state["eligible_scopes"], *state["ineligible_scopes"]]
    }
    summaries, audits = resolve_variant_capacities_and_metrics(
        request=state["request"],
        instructions=state["instructions"],
        scopes_by_id=scopes_by_id,
        deliveries=state["deliveries"],
        assignment_methods_by_del=state["assignment_methods_by_del"],
    )
    return {
        "variant_scope_summaries": summaries,
        "audit_trail": audits,
    }


def _construct_evidence_package_node(state: DataFoundationState) -> dict[str, object]:
    pkg = assemble_case_evidence_package(
        case_id=state["case_id"],
        sync_status=state["sync_report"].status,
        request=state["request"],
        campaign_brief=state["campaign_brief"],
        instructions=state["instructions"],
        eligible_scopes=state["eligible_scopes"],
        ineligible_scopes=state["ineligible_scopes"],
        peer_scopes=state["peer_scopes"],
        deliveries=state["deliveries"],
        variant_scope_summaries=state["variant_scope_summaries"],
        ab_comparisons=state["ab_comparisons"],
        peer_deliveries=state["peer_deliveries"],
        campaign_ads=list(state["campaign_ads"].values()),
        audit_trail=state.get("audit_trail", []),
    )
    cache_dir = Path(state.get("cache_dir") or CACHE_DIR)
    append_audit_event(
        event_type="langgraph_case_evidence",
        status="success",
        details={
            "case_id": pkg.case_id,
            "sync_status": pkg.sync_status,
            "eligible_scopes": len(pkg.eligible_scopes),
            "deliveries": len(pkg.deliveries),
            "summaries": len(pkg.variant_scope_summaries),
            "warnings": sum(1 for a in pkg.audit_trail if a.severity == "warning"),
        },
        audit_path=cache_dir / AUDIT_LOG_PATH.name,
    )
    return {"evidence_package": pkg}


def build_data_foundation_graph():
    """Compile the deterministic LangGraph StateGraph for case evidence assembly."""
    builder = StateGraph(DataFoundationState)
    builder.add_node("ensure_data_foundation", _ensure_data_foundation_node)
    builder.add_node("load_request_and_brief", _load_request_and_brief_node)
    builder.add_node("resolve_scopes", _resolve_scopes_node)
    builder.add_node("resolve_deliveries_and_snapshots", _resolve_deliveries_and_snapshots_node)
    builder.add_node("validate_quality_and_pooling", _validate_quality_and_pooling_node)
    builder.add_node("extract_instructions", _extract_instructions_node)
    builder.add_node("resolve_capacities_and_metrics", _resolve_capacities_and_metrics_node)
    builder.add_node("construct_evidence_package", _construct_evidence_package_node)

    builder.add_edge(START, "ensure_data_foundation")
    builder.add_edge("ensure_data_foundation", "load_request_and_brief")
    builder.add_edge("load_request_and_brief", "resolve_scopes")
    builder.add_edge("resolve_scopes", "resolve_deliveries_and_snapshots")
    builder.add_edge("resolve_deliveries_and_snapshots", "validate_quality_and_pooling")
    builder.add_edge("validate_quality_and_pooling", "extract_instructions")
    builder.add_edge("extract_instructions", "resolve_capacities_and_metrics")
    builder.add_edge("resolve_capacities_and_metrics", "construct_evidence_package")
    builder.add_edge("construct_evidence_package", END)

    return builder.compile()


_COMPILED_GRAPH = build_data_foundation_graph()


def run_data_foundation_graph(
    case_id: str,
    *,
    dataset_dir: Path = DATASET_DIR,
    cache_dir: Path = CACHE_DIR,
    force_sync: bool = False,
) -> CaseEvidencePackage:
    """Invoke the compiled LangGraph data-foundation workflow for a given case_id."""
    final_state = _COMPILED_GRAPH.invoke(
        {
            "case_id": case_id,
            "dataset_dir": str(dataset_dir),
            "cache_dir": str(cache_dir),
            "force_sync": force_sync,
            "audit_trail": [],
        }
    )
    return final_state["evidence_package"]
