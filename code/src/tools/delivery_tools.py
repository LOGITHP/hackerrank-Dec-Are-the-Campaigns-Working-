"""Category 3: Delivery & Pooling tools (4 tools)."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any

from pydantic import Field

from data_foundation.quality_and_pooling import validate_delivery_pooling
from src.data.temporal_audit import ReportVersionResolver
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    open_pandas_loader,
    open_repository,
    registered_tool,
)


class LoadDeliveryRecordsInput(CaseToolInput):
    include_peer: bool = False
    apply_as_of: bool = True


class LoadDeliveryRecordsOutput(ToolOutputBase):
    case_id: str
    as_of: str
    deliveries: list[dict[str, Any]] = Field(default_factory=list)
    peer_deliveries: list[dict[str, Any]] = Field(default_factory=list)
    excluded_future_delivery_ids: list[str] = Field(default_factory=list)


class ValidateDeliveryRecordsOutput(ToolOutputBase):
    case_id: str
    valid: bool
    valid_delivery_ids: list[str] = Field(default_factory=list)
    excluded_delivery_ids: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class ResolveDeliveryDuplicatesOutput(ToolOutputBase):
    case_id: str
    groups: list[dict[str, Any]] = Field(default_factory=list)
    non_poolable_pairs: list[dict[str, Any]] = Field(default_factory=list)


class ResolveDeliveryScopeRelationshipsInput(CaseToolInput):
    include_peer: bool = True


class ResolveDeliveryScopeRelationshipsOutput(ToolOutputBase):
    case_id: str
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    by_scope_id: dict[str, list[str]] = Field(default_factory=dict)
    by_ad_id: dict[str, list[str]] = Field(default_factory=dict)


@registered_tool(
    name="load_delivery_records",
    category="delivery",
    description="Load delivery records for a case with optional as_of cutoff filtering and peer deliveries.",
    input_schema=LoadDeliveryRecordsInput,
    output_schema=LoadDeliveryRecordsOutput,
)
def load_delivery_records(params: LoadDeliveryRecordsInput) -> LoadDeliveryRecordsOutput:
    if params.apply_as_of:
        pkg = load_case_package(
            params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
        )
        excluded = [
            ev.source_id
            for ev in pkg.audit_trail
            if ev.code == "future_delivery_excluded" and ev.source_id
        ]
        peer_list = dump_models(pkg.peer_deliveries) if params.include_peer else []
        return LoadDeliveryRecordsOutput(
            case_id=pkg.case_id,
            as_of=pkg.as_of,
            deliveries=dump_models(pkg.deliveries),
            peer_deliveries=peer_list,
            excluded_future_delivery_ids=excluded,
            source_ids=dedupe_source_ids(
                pkg.case_id,
                [d.delivery_id for d in pkg.deliveries],
                [d.delivery_id for d in pkg.peer_deliveries] if params.include_peer else [],
            ),
        )

    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        req = repo.get_request(params.case_id)
        deliveries = repo.get_deliveries_for_case(params.case_id)
        peer_dels = []
        if params.include_peer:
            peer_scopes = repo.get_peer_scopes(req.campaign_id)
            peer_dels = repo.get_deliveries_for_scopes([s.scope_id for s in peer_scopes])
    return LoadDeliveryRecordsOutput(
        case_id=req.case_id,
        as_of=req.as_of,
        deliveries=dump_models(deliveries),
        peer_deliveries=dump_models(peer_dels),
        source_ids=dedupe_source_ids(
            req.case_id,
            [d.delivery_id for d in deliveries],
            [d.delivery_id for d in peer_dels],
        ),
    )


@registered_tool(
    name="validate_delivery_records",
    category="delivery",
    description="Validate delivery temporal cutoffs (delivery_date <= as_of), impressions/clicks, and non-negative spend.",
    input_schema=CaseToolInput,
    output_schema=ValidateDeliveryRecordsOutput,
)
def validate_delivery_records(params: CaseToolInput) -> ValidateDeliveryRecordsOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        audit = ReportVersionResolver().audit_case(repo, params.case_id)
        req = repo.get_request(params.case_id)

    issues: list[str] = []
    valid_ids: list[str] = []
    for d in audit.deliveries:
        valid_ids.append(d.delivery_id)
        if d.impressions < 0 or d.clicks < 0 or d.clicks > d.impressions:
            issues.append(
                f"{d.delivery_id}: invalid impressions/clicks ({d.impressions}/{d.clicks})."
            )
        if d.spend_usd < Decimal("0"):
            issues.append(f"{d.delivery_id}: negative spend_usd={d.spend_usd}.")

    excluded_ids = [
        dec.source_id
        for dec in audit.all_row_decisions
        if dec.table == "deliveries" and dec.status == "excluded_future_reported"
    ]
    return ValidateDeliveryRecordsOutput(
        case_id=req.case_id,
        valid=len(issues) == 0,
        valid_delivery_ids=valid_ids,
        excluded_delivery_ids=excluded_ids,
        issues=issues,
        source_ids=dedupe_source_ids(req.case_id, valid_ids),
    )


@registered_tool(
    name="resolve_delivery_duplicates",
    category="delivery",
    description="Detect multi-delivery (scope_id, ad_id) blocks and classify poolable vs not_poolable using assignment reconciliation.",
    input_schema=CaseToolInput,
    output_schema=ResolveDeliveryDuplicatesOutput,
)
def resolve_delivery_duplicates(params: CaseToolInput) -> ResolveDeliveryDuplicatesOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    groups: list[dict[str, Any]] = []
    non_poolable: list[dict[str, Any]] = []

    for v in pkg.variant_scope_summaries:
        item = {
            "scope_id": v.scope_id,
            "ad_id": v.ad_id,
            "delivery_ids": list(v.delivery_ids),
            "delivery_count": v.delivery_count,
            "poolability_status": v.poolability_status,
            "pooling_reason": v.pooling_reason,
        }
        groups.append(item)
        if v.poolability_status == "not_poolable":
            non_poolable.append(item)

    # Also verify A/B arms explicitly via canonical validate_delivery_pooling
    for comp in pkg.ab_comparisons:
        for arm in comp.arms:
            if len(arm.delivery_ids) > 1 and arm.poolability_status == "not_poolable":
                status, reason, _ = validate_delivery_pooling(
                    delivery_ids=arm.delivery_ids,
                    norm_assignment_methods=[arm.norm_assignment_method],
                    context_label=f"{comp.comparison_id}.{arm.arm_id}",
                )
                if status == "not_poolable":
                    non_poolable.append(
                        {
                            "comparison_id": comp.comparison_id,
                            "arm_id": arm.arm_id,
                            "delivery_ids": arm.delivery_ids,
                            "poolability_status": status,
                            "pooling_reason": reason,
                        }
                    )

    return ResolveDeliveryDuplicatesOutput(
        case_id=pkg.case_id,
        groups=groups,
        non_poolable_pairs=non_poolable,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [d.delivery_id for d in pkg.deliveries],
            [c.comparison_id for c in pkg.ab_comparisons],
        ),
    )


@registered_tool(
    name="resolve_delivery_scope_relationships",
    category="delivery",
    description="Map deliveries to their client/peer scope metadata and ad_id groupings.",
    input_schema=ResolveDeliveryScopeRelationshipsInput,
    output_schema=ResolveDeliveryScopeRelationshipsOutput,
)
def resolve_delivery_scope_relationships(
    params: ResolveDeliveryScopeRelationshipsInput,
) -> ResolveDeliveryScopeRelationshipsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    loader = open_pandas_loader(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    _ = loader.summarize_case_deliveries(params.case_id, as_of=pkg.as_of)

    scope_map = {
        s.scope_id: s
        for s in [*pkg.eligible_scopes, *pkg.ineligible_scopes, *pkg.peer_scopes]
    }
    by_scope: dict[str, list[str]] = defaultdict(list)
    by_ad: dict[str, list[str]] = defaultdict(list)
    rels: list[dict[str, Any]] = []

    all_dels = list(pkg.deliveries)
    if params.include_peer:
        all_dels.extend(pkg.peer_deliveries)

    for d in all_dels:
        sc = scope_map.get(d.scope_id)
        is_peer = d.ad.ad_source == "peer" or (sc is not None and sc.case_id is None)
        by_scope[d.scope_id].append(d.delivery_id)
        by_ad[d.ad_id].append(d.delivery_id)
        rels.append(
            {
                "delivery_id": d.delivery_id,
                "scope_id": d.scope_id,
                "ad_id": d.ad_id,
                "delivery_date": d.delivery_date,
                "is_peer": is_peer,
                "eligible_scope": sc.eligible if sc is not None else None,
                "region": sc.norm_region if sc is not None else None,
                "platform": sc.platform if sc is not None else None,
                "channel": sc.channel if sc is not None else None,
            }
        )

    return ResolveDeliveryScopeRelationshipsOutput(
        case_id=pkg.case_id,
        relationships=rels,
        by_scope_id=dict(by_scope),
        by_ad_id=dict(by_ad),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [r["delivery_id"] for r in rels],
            list(by_scope.keys()),
            list(by_ad.keys()),
        ),
    )
