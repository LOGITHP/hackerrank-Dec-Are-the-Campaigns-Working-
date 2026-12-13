"""Category 5: Advertisement Catalog, Media Paths, and Ad Limits tools (6 tools)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from data_foundation.normalizer import split_media_paths, validate_media_asset_path
from src.data.canonical_models import Advertisement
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


class LoadAdCatalogInput(BaseModel):
    campaign_id: str | None = None
    case_id: str | None = None
    ad_source: Literal["all", "campaign", "peer"] = "all"
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_campaign_or_case(self) -> LoadAdCatalogInput:
        if (not self.campaign_id or not self.campaign_id.strip()) and (
            not self.case_id or not self.case_id.strip()
        ):
            raise ValueError("Either 'campaign_id' or 'case_id' must be provided.")
        return self


class LoadAdCatalogOutput(ToolOutputBase):
    campaign_id: str
    ads: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


class NormalizeAdFieldsInput(BaseModel):
    case_id: str | None = None
    campaign_id: str | None = None
    ad_ids: list[str] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_selector(self) -> NormalizeAdFieldsInput:
        if (
            (not self.case_id or not self.case_id.strip())
            and (not self.campaign_id or not self.campaign_id.strip())
            and not self.ad_ids
        ):
            raise ValueError("Provide 'case_id', 'campaign_id', or 'ad_ids'.")
        return self


class NormalizeAdFieldsOutput(ToolOutputBase):
    ads: list[dict[str, Any]] = Field(default_factory=list)


class ResolveAdMediaPathsInput(BaseModel):
    ad_id: str | None = None
    case_id: str | None = None
    campaign_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_selector(self) -> ResolveAdMediaPathsInput:
        if (
            (not self.ad_id or not self.ad_id.strip())
            and (not self.case_id or not self.case_id.strip())
            and (not self.campaign_id or not self.campaign_id.strip())
        ):
            raise ValueError("Provide 'ad_id', 'case_id', or 'campaign_id'.")
        return self


class ResolveAdMediaPathsOutput(ToolOutputBase):
    resolved_ads: list[dict[str, Any]] = Field(default_factory=list)


class LoadAdLimitsInput(BaseModel):
    case_id: str | None = None
    scope_ids: list[str] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_scopes(self) -> LoadAdLimitsInput:
        if (not self.case_id or not self.case_id.strip()) and not self.scope_ids:
            raise ValueError("Either 'case_id' or 'scope_ids' must be provided.")
        return self


class LoadAdLimitsOutput(ToolOutputBase):
    ad_limits: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


class ResolveEffectiveAdLimitsOutput(ToolOutputBase):
    case_id: str
    as_of: str
    active_limits: list[dict[str, Any]] = Field(default_factory=list)
    upcoming_limits: list[dict[str, Any]] = Field(default_factory=list)
    row_decisions: list[dict[str, Any]] = Field(default_factory=list)


class ValidateAdScopeCompatibilityInput(CaseToolInput):
    scope_id: str | None = None
    ad_id: str | None = None


class ValidateAdScopeCompatibilityOutput(ToolOutputBase):
    case_id: str
    compatible_pairs: list[dict[str, Any]] = Field(default_factory=list)
    incompatible_pairs: list[dict[str, Any]] = Field(default_factory=list)


def _load_ads_for_selector(
    *,
    case_id: str | None,
    campaign_id: str | None,
    ad_ids: list[str] | None = None,
    dataset_dir: str | None = None,
    cache_dir: str | None = None,
) -> tuple[str | None, list[Advertisement]]:
    with open_repository(dataset_dir=dataset_dir, cache_dir=cache_dir) as repo:
        camp_id = campaign_id.strip() if campaign_id else None
        if not camp_id and case_id:
            camp_id = repo.get_request(case_id.strip()).campaign_id
        if camp_id:
            ads = repo.get_campaign_ads(camp_id)
            if ad_ids:
                wanted = set(ad_ids)
                ads = [a for a in ads if a.ad_id in wanted]
            return camp_id, ads
        assert ad_ids
        ads = [repo.get_ad(aid) for aid in ad_ids]
        return (ads[0].campaign_id if ads else None), ads


@registered_tool(
    name="load_ad_catalog",
    category="advertisement",
    description="Load campaign and peer advertisements with copy, CTA, and split media assets.",
    input_schema=LoadAdCatalogInput,
    output_schema=LoadAdCatalogOutput,
)
def load_ad_catalog(params: LoadAdCatalogInput) -> LoadAdCatalogOutput:
    camp_id, ads = _load_ads_for_selector(
        case_id=params.case_id,
        campaign_id=params.campaign_id,
        dataset_dir=params.dataset_dir,
        cache_dir=params.cache_dir,
    )
    if params.ad_source != "all":
        ads = [a for a in ads if a.ad_source == params.ad_source]
    return LoadAdCatalogOutput(
        campaign_id=camp_id or "",
        ads=dump_models(ads),
        count=len(ads),
        source_ids=dedupe_source_ids(params.case_id, camp_id, [a.ad_id for a in ads]),
    )


@registered_tool(
    name="normalize_ad_fields",
    category="advertisement",
    description="Return ads with raw vs Unicode-normalized brand, ad_copy, and CTA fields.",
    input_schema=NormalizeAdFieldsInput,
    output_schema=NormalizeAdFieldsOutput,
)
def normalize_ad_fields(params: NormalizeAdFieldsInput) -> NormalizeAdFieldsOutput:
    camp_id, ads = _load_ads_for_selector(
        case_id=params.case_id,
        campaign_id=params.campaign_id,
        ad_ids=params.ad_ids,
        dataset_dir=params.dataset_dir,
        cache_dir=params.cache_dir,
    )
    normalized = [Advertisement.model_validate(a.model_dump()) for a in ads]
    return NormalizeAdFieldsOutput(
        ads=dump_models(normalized),
        source_ids=dedupe_source_ids(params.case_id, camp_id, [a.ad_id for a in normalized]),
    )


@registered_tool(
    name="resolve_ad_media_paths",
    category="advertisement",
    description="Split carousel newline media_path entries and validate containment inside dataset/media/.",
    input_schema=ResolveAdMediaPathsInput,
    output_schema=ResolveAdMediaPathsOutput,
)
def resolve_ad_media_paths(params: ResolveAdMediaPathsInput) -> ResolveAdMediaPathsOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    camp_id, ads = _load_ads_for_selector(
        case_id=params.case_id,
        campaign_id=params.campaign_id,
        ad_ids=[params.ad_id] if params.ad_id else None,
        dataset_dir=params.dataset_dir,
        cache_dir=params.cache_dir,
    )
    resolved_ads: list[dict[str, Any]] = []
    for ad in ads:
        raw_parts = split_media_paths(ad.raw_media_path)
        checked = [
            validate_media_asset_path(p, dataset_dir=cfg.dataset_dir, media_dir=cfg.media_dir)
            for p in raw_parts
        ]
        resolved_ads.append(
            {
                "ad_id": ad.ad_id,
                "ad_source": ad.ad_source,
                "media_status": ad.media_status,
                "is_carousel": len(raw_parts) > 1 or ad.is_carousel,
                "media_assets": checked,
            }
        )
    return ResolveAdMediaPathsOutput(
        resolved_ads=resolved_ads,
        source_ids=dedupe_source_ids(params.case_id, camp_id, [a.ad_id for a in ads]),
    )


@registered_tool(
    name="load_ad_limits",
    category="advertisement",
    description="Load raw ad_limits records for a case_id or explicit scope_ids.",
    input_schema=LoadAdLimitsInput,
    output_schema=LoadAdLimitsOutput,
)
def load_ad_limits(params: LoadAdLimitsInput) -> LoadAdLimitsOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        if params.scope_ids:
            sids = list(params.scope_ids)
        else:
            assert params.case_id is not None
            repo.get_request(params.case_id)
            sids = [s.scope_id for s in repo.get_case_scopes(params.case_id)]
        limits = repo.get_ad_limits(sids)
    return LoadAdLimitsOutput(
        ad_limits=dump_models(limits),
        count=len(limits),
        source_ids=dedupe_source_ids(params.case_id, sids, [lim.limit_id for lim in limits]),
    )


@registered_tool(
    name="resolve_effective_ad_limits",
    category="advertisement",
    description="Enforce reported_on <= as_of and effective_on <= as_of on ad_limits and parse block/contribution terms.",
    input_schema=CaseToolInput,
    output_schema=ResolveEffectiveAdLimitsOutput,
)
def resolve_effective_ad_limits(params: CaseToolInput) -> ResolveEffectiveAdLimitsOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        audit = ReportVersionResolver().audit_case(repo, params.case_id)

    active_by_id = {
        d.active_ad_limit.limit_id: d.active_ad_limit.model_dump(mode="json")
        for d in pkg.deliveries
        if d.active_ad_limit is not None
    }
    upcoming_by_id = {
        up.limit_id: up.model_dump(mode="json")
        for d in pkg.deliveries
        for up in d.upcoming_ad_limits
    }
    # Include any active/upcoming limits on scopes without deliveries from audit
    for lim in audit.ad_limits.active:
        active_by_id.setdefault(lim.limit_id, lim.model_dump(mode="json"))
    for lim in audit.ad_limits.upcoming:
        upcoming_by_id.setdefault(lim.limit_id, lim.model_dump(mode="json"))

    active_list = list(active_by_id.values())
    upcoming_list = list(upcoming_by_id.values())
    return ResolveEffectiveAdLimitsOutput(
        case_id=pkg.case_id,
        as_of=pkg.as_of,
        active_limits=active_list,
        upcoming_limits=upcoming_list,
        row_decisions=dump_models(audit.ad_limits.row_decisions),
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [x["limit_id"] for x in active_list],
        ),
    )


@registered_tool(
    name="validate_ad_scope_compatibility",
    category="advertisement",
    description="Check (scope_id, ad_id) compatibility for eligibility, bookability, spend caps, and ad_source.",
    input_schema=ValidateAdScopeCompatibilityInput,
    output_schema=ValidateAdScopeCompatibilityOutput,
)
def validate_ad_scope_compatibility(
    params: ValidateAdScopeCompatibilityInput,
) -> ValidateAdScopeCompatibilityOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    ad_map = {a.ad_id: a for a in pkg.campaign_ads}
    compatible: list[dict[str, Any]] = []
    incompatible: list[dict[str, Any]] = []

    for v in pkg.variant_scope_summaries:
        if params.scope_id and v.scope_id != params.scope_id:
            continue
        if params.ad_id and v.ad_id != params.ad_id:
            continue
        ad_obj = ad_map.get(v.ad_id)
        ad_source = ad_obj.ad_source if ad_obj is not None else "unknown"
        reasons = list(v.non_bookable_reasons)
        if ad_source == "peer":
            reasons.append("peer_ad_not_fundable")
        is_compat = v.eligible_scope and v.bookable and ad_source == "campaign"
        entry = {
            "scope_id": v.scope_id,
            "ad_id": v.ad_id,
            "ad_source": ad_source,
            "eligible_scope": v.eligible_scope,
            "bookable": v.bookable,
            "effective_max_spend_usd": str(v.effective_max_spend_usd),
            "remaining_capacity": v.remaining_capacity,
            "reasons": reasons,
        }
        if is_compat:
            compatible.append(entry)
        else:
            incompatible.append(entry)

    return ValidateAdScopeCompatibilityOutput(
        case_id=pkg.case_id,
        compatible_pairs=compatible,
        incompatible_pairs=incompatible,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [p["scope_id"] for p in [*compatible, *incompatible]],
            [p["ad_id"] for p in [*compatible, *incompatible]],
        ),
    )
