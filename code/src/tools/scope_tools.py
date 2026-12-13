"""Category 2: Scope & Market Collision tools (6 tools)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, model_validator

from data_foundation.normalizer import to_decimal
from src.data.canonical_models import CaseScope
from src.tools.tool_registry import (
    CaseToolInput,
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    open_repository,
    registered_tool,
)


class LoadCaseScopesInput(CaseToolInput):
    include_peer_scopes: bool = True


class LoadCaseScopesOutput(ToolOutputBase):
    case_id: str
    case_scopes: list[dict[str, Any]] = Field(default_factory=list)
    peer_scopes: list[dict[str, Any]] = Field(default_factory=list)


class NormalizeScopeDimensionsInput(BaseModel):
    case_id: str | None = None
    scopes: list[dict[str, Any]] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_scopes(self) -> NormalizeScopeDimensionsInput:
        if (not self.case_id or not self.case_id.strip()) and self.scopes is None:
            raise ValueError("Either 'case_id' or 'scopes' must be provided.")
        return self


class NormalizeScopeDimensionsOutput(ToolOutputBase):
    normalized_scopes: list[dict[str, Any]] = Field(default_factory=list)
    adjustments_count: int = 0


class DetectScopeCollisionsOutput(ToolOutputBase):
    case_id: str
    has_collisions: bool
    collisions: list[dict[str, Any]] = Field(default_factory=list)
    colliding_scope_ids: list[str] = Field(default_factory=list)


class ResolveScopeEligibilityOutput(ToolOutputBase):
    case_id: str
    eligible_scopes: list[dict[str, Any]] = Field(default_factory=list)
    ineligible_scopes: list[dict[str, Any]] = Field(default_factory=list)
    peer_scopes: list[dict[str, Any]] = Field(default_factory=list)


class ResolveScopeCapsOutput(ToolOutputBase):
    case_id: str
    budget_usd: str
    scope_caps: list[dict[str, Any]] = Field(default_factory=list)
    audit_events: list[dict[str, Any]] = Field(default_factory=list)


class ValidateScopeAssignmentInput(CaseToolInput):
    scope_id: str | None = None
    assignments: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def _require_target(self) -> ValidateScopeAssignmentInput:
        if (not self.scope_id or not self.scope_id.strip()) and not self.assignments:
            raise ValueError("Either 'scope_id' or 'assignments' must be provided.")
        return self


class ValidateScopeAssignmentOutput(ToolOutputBase):
    case_id: str
    valid: bool
    errors: list[str] = Field(default_factory=list)
    eligible_scope_ids: list[str] = Field(default_factory=list)


@registered_tool(
    name="load_case_scopes",
    category="scope",
    description="Load client case_scopes and optional campaign peer scopes from normalized.sqlite.",
    input_schema=LoadCaseScopesInput,
    output_schema=LoadCaseScopesOutput,
)
def load_case_scopes(params: LoadCaseScopesInput) -> LoadCaseScopesOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        req = repo.get_request(params.case_id)
        case_scopes = repo.get_case_scopes(params.case_id)
        peer_scopes = repo.get_peer_scopes(req.campaign_id) if params.include_peer_scopes else []
    return LoadCaseScopesOutput(
        case_id=params.case_id,
        case_scopes=dump_models(case_scopes),
        peer_scopes=dump_models(peer_scopes),
        source_ids=dedupe_source_ids(
            params.case_id,
            [s.scope_id for s in case_scopes],
            [s.scope_id for s in peer_scopes],
        ),
    )


@registered_tool(
    name="normalize_scope_dimensions",
    category="scope",
    description="Normalize scope region, audience, language BCP-47 tags, and age-band labels without inferring missing values.",
    input_schema=NormalizeScopeDimensionsInput,
    output_schema=NormalizeScopeDimensionsOutput,
)
def normalize_scope_dimensions(
    params: NormalizeScopeDimensionsInput,
) -> NormalizeScopeDimensionsOutput:
    if params.scopes is not None:
        normalized = [CaseScope.model_validate(item) for item in params.scopes]
    else:
        assert params.case_id is not None
        with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
            repo.get_request(params.case_id)
            normalized = repo.get_case_scopes(params.case_id)

    adjustments = sum(
        1
        for s in normalized
        if (s.raw_region != s.norm_region)
        or (s.raw_language != s.norm_language)
        or (s.raw_age_band != s.norm_age_band)
        or (s.raw_audience != s.norm_audience)
    )
    return NormalizeScopeDimensionsOutput(
        normalized_scopes=dump_models(normalized),
        adjustments_count=adjustments,
        source_ids=dedupe_source_ids(params.case_id, [s.scope_id for s in normalized]),
    )


@registered_tool(
    name="detect_scope_collisions",
    category="scope",
    description="Detect (norm_region, platform, channel) collisions across a case's scopes.",
    input_schema=CaseToolInput,
    output_schema=DetectScopeCollisionsOutput,
)
def detect_scope_collisions(params: CaseToolInput) -> DetectScopeCollisionsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    all_client = [*pkg.eligible_scopes, *pkg.ineligible_scopes]
    colliding = [s.scope_id for s in all_client if s.has_market_collision]
    collision_events = [
        {
            "key": ev.details.get("key"),
            "scope_ids": ev.details.get("scope_ids", []),
            "message": ev.message,
        }
        for ev in pkg.audit_trail
        if ev.code == "scope_market_collision"
    ]
    return DetectScopeCollisionsOutput(
        case_id=pkg.case_id,
        has_collisions=bool(colliding),
        collisions=collision_events,
        colliding_scope_ids=colliding,
        source_ids=dedupe_source_ids(pkg.case_id, colliding, [s.scope_id for s in all_client]),
    )


@registered_tool(
    name="resolve_scope_eligibility",
    category="scope",
    description="Separate eligible client scopes, ineligible scopes, and read-only peer scopes.",
    input_schema=CaseToolInput,
    output_schema=ResolveScopeEligibilityOutput,
)
def resolve_scope_eligibility(params: CaseToolInput) -> ResolveScopeEligibilityOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    return ResolveScopeEligibilityOutput(
        case_id=pkg.case_id,
        eligible_scopes=dump_models(pkg.eligible_scopes),
        ineligible_scopes=dump_models(pkg.ineligible_scopes),
        peer_scopes=dump_models(pkg.peer_scopes),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [s.scope_id for s in pkg.eligible_scopes],
            [s.scope_id for s in pkg.ineligible_scopes],
            [s.scope_id for s in pkg.peer_scopes],
        ),
    )


@registered_tool(
    name="resolve_scope_caps",
    category="scope",
    description="Compute effective per-scope spend caps bounded by eligibility and case budget.",
    input_schema=CaseToolInput,
    output_schema=ResolveScopeCapsOutput,
)
def resolve_scope_caps(params: CaseToolInput) -> ResolveScopeCapsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    caps = [
        {
            "scope_id": s.scope_id,
            "eligible": s.eligible,
            "scope_max_spend_usd": str(s.scope_max_spend_usd)
            if s.scope_max_spend_usd is not None
            else None,
            "effective_scope_cap_usd": str(s.effective_scope_cap_usd)
            if s.effective_scope_cap_usd is not None
            else None,
            "has_market_collision": s.has_market_collision,
        }
        for s in [*pkg.eligible_scopes, *pkg.ineligible_scopes]
    ]
    cap_audits = [
        a.model_dump(mode="json")
        for a in pkg.audit_trail
        if a.stage == "scope_resolution"
    ]
    return ResolveScopeCapsOutput(
        case_id=pkg.case_id,
        budget_usd=str(pkg.request.budget_usd),
        scope_caps=caps,
        audit_events=cap_audits,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [s.scope_id for s in [*pkg.eligible_scopes, *pkg.ineligible_scopes]],
        ),
    )


@registered_tool(
    name="validate_scope_assignment",
    category="scope",
    description="Validate proposed scope_id or scope-spend assignments against case eligibility and scope caps.",
    input_schema=ValidateScopeAssignmentInput,
    output_schema=ValidateScopeAssignmentOutput,
)
def validate_scope_assignment(
    params: ValidateScopeAssignmentInput,
) -> ValidateScopeAssignmentOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    elig_map = {s.scope_id: s for s in pkg.eligible_scopes if s.eligible is not False}
    errors: list[str] = []

    if params.scope_id:
        if params.scope_id not in elig_map:
            errors.append(f"scope_id '{params.scope_id}' is ineligible or does not belong to {pkg.case_id}.")

    spend_by_scope: dict[str, Decimal] = {}
    for idx, item in enumerate(params.assignments or []):
        sid = str(item.get("scope_id") or "").strip()
        if not sid or sid not in elig_map:
            errors.append(f"assignments[{idx}]: scope_id '{sid}' is ineligible for {pkg.case_id}.")
            continue
        raw_amt = item.get("allocation_usd")
        if raw_amt is not None:
            amt = to_decimal(raw_amt, field_name=f"assignments[{idx}].allocation_usd")
            if amt is None or amt <= Decimal("0"):
                errors.append(f"assignments[{idx}]: allocation_usd must be positive.")
            else:
                spend_by_scope[sid] = spend_by_scope.get(sid, Decimal("0")) + amt

    for sid, spend in spend_by_scope.items():
        cap = elig_map[sid].effective_scope_cap_usd
        if cap is not None and spend > cap:
            errors.append(f"scope_id '{sid}' spend ${spend} exceeds effective scope cap ${cap}.")

    return ValidateScopeAssignmentOutput(
        case_id=pkg.case_id,
        valid=len(errors) == 0,
        errors=errors,
        eligible_scope_ids=sorted(elig_map.keys()),
        source_ids=dedupe_source_ids(pkg.case_id, sorted(elig_map.keys())),
    )
