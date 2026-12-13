"""Canonical Pydantic v2 entities for the Marketing Campaign Decision Agent."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from data_foundation.normalizer import (
    normalize_age_band,
    normalize_categorical,
    normalize_language_tag,
    normalize_matching_text,
    to_decimal,
)


def _coerce_optional_decimal(value: Any, field_name: str) -> Decimal | None:
    return to_decimal(value, field_name=field_name)


def _coerce_required_decimal(value: Any, field_name: str) -> Decimal:
    res = to_decimal(value, field_name=field_name)
    if res is None:
        raise ValueError(f"{field_name} cannot be None or empty")
    return res


def _decimal_to_json_number(val: Decimal) -> int | float:
    """Convert exact Decimal to clean int when whole-dollar, else 2-decimal rounded float."""
    quantized = val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantized == quantized.to_integral_value():
        return int(quantized)
    return float(quantized)


class MarketingRequest(BaseModel):
    """Normalized marketing request preserving raw question alongside matching text."""

    model_config = ConfigDict(from_attributes=True)

    case_id: str
    dataset_split: Literal["scored", "sample"] = "scored"
    campaign_id: str
    raw_question: str
    norm_question: str
    as_of: str
    decision_deadline: str
    budget_usd: Decimal
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    success_event: str
    outcome_value_usd: Decimal | None = None
    incentive_cost_usd: Decimal | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: Decimal

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "raw_question" not in updated and "question" in updated:
                updated["raw_question"] = updated["question"]
            if "norm_question" not in updated and "raw_question" in updated:
                updated["norm_question"] = normalize_matching_text(updated["raw_question"]) or ""
            return updated
        return data

    @field_validator("budget_usd", "secondary_limit_pct", mode="before")
    @classmethod
    def _val_req_dec(cls, value: Any, info: Any) -> Decimal:
        return _coerce_required_decimal(value, info.field_name)

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class CampaignBrief(BaseModel):
    """Parsed campaign brief with raw Markdown preserved."""

    model_config = ConfigDict(from_attributes=True)

    campaign_id: str
    brief_file: str
    title: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_text: str
    total_budget_usd: Decimal | None = None
    testing_allowance_text: str
    testing_allowance_usd: Decimal | None = None
    decision_deadline_text: str
    raw_markdown: str

    @field_validator("total_budget_usd", "testing_allowance_usd", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class CaseScope(BaseModel):
    """Client or peer scope preserving raw values alongside normalized dimensions."""

    model_config = ConfigDict(from_attributes=True)

    scope_id: str
    case_id: str | None = None
    country: str
    raw_region: str | None = None
    norm_region: str | None = None
    raw_audience: str
    norm_audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    raw_language: str | None = None
    norm_language: str | None = None
    raw_age_band: str | None = None
    norm_age_band: str | None = None
    eligible: bool | None = None
    max_spend_usd: Decimal | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "raw_region" not in updated and "region" in updated:
                updated["raw_region"] = updated["region"]
            if "norm_region" not in updated and "raw_region" in updated:
                updated["norm_region"] = normalize_categorical(updated["raw_region"])
            if "raw_audience" not in updated and "audience" in updated:
                updated["raw_audience"] = updated["audience"]
            if "norm_audience" not in updated and "raw_audience" in updated:
                updated["norm_audience"] = (
                    normalize_matching_text(updated["raw_audience"]) or updated["raw_audience"]
                )
            if "raw_language" not in updated and "language" in updated:
                updated["raw_language"] = updated["language"]
            if "norm_language" not in updated and "raw_language" in updated:
                updated["norm_language"] = normalize_language_tag(updated["raw_language"])
            if "raw_age_band" not in updated and "age_band" in updated:
                updated["raw_age_band"] = updated["age_band"]
            if "norm_age_band" not in updated and "raw_age_band" in updated:
                updated["norm_age_band"] = normalize_age_band(updated["raw_age_band"])
            return updated
        return data

    @field_validator("max_spend_usd", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class Delivery(BaseModel):
    """Ad delivery record tied to one (scope_id, ad_id)."""

    model_config = ConfigDict(from_attributes=True)

    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    spend_usd: Decimal
    ctr_pct: Decimal | None = None

    @field_validator("spend_usd", mode="before")
    @classmethod
    def _val_req_dec(cls, value: Any, info: Any) -> Decimal:
        return _coerce_required_decimal(value, info.field_name)

    @field_validator("ctr_pct", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class MediaAsset(BaseModel):
    """Single validated image or video asset belonging to an advertisement."""

    model_config = ConfigDict(from_attributes=True)

    ad_id: str | None = None
    carousel_index: int = 0
    raw_path: str
    norm_path: str
    media_type: Literal["image", "video", "unknown"]
    path_safe: bool
    exists_on_disk: bool
    file_size_bytes: int | None = None
    error: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_exists_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "exists_on_disk" not in data and "exists" in data:
            updated = dict(data)
            updated["exists_on_disk"] = updated["exists"]
            return updated
        return data


class Advertisement(BaseModel):
    """Campaign or peer advertisement catalog record with split media assets."""

    model_config = ConfigDict(from_attributes=True)

    ad_id: str
    campaign_id: str
    ad_source: Literal["campaign", "peer"]
    raw_brand: str
    norm_brand: str
    raw_ad_copy: str | None = None
    norm_ad_copy: str | None = None
    has_ad_copy: bool = False
    raw_cta: str | None = None
    norm_cta: str | None = None
    has_cta: bool = False
    raw_media_path: str = ""
    media_status: Literal["present", "empty_text_only", "missing_or_invalid"] = "empty_text_only"
    is_carousel: bool = False
    media_assets: list[MediaAsset] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "raw_brand" not in updated and "brand" in updated:
                updated["raw_brand"] = updated["brand"]
            if "norm_brand" not in updated and "raw_brand" in updated:
                updated["norm_brand"] = normalize_matching_text(updated["raw_brand"]) or updated["raw_brand"]
            if "raw_ad_copy" not in updated and "ad_copy" in updated:
                updated["raw_ad_copy"] = updated["ad_copy"]
            if "norm_ad_copy" not in updated and "raw_ad_copy" in updated:
                updated["norm_ad_copy"] = normalize_matching_text(updated["raw_ad_copy"])
            if "has_ad_copy" not in updated:
                raw_copy = updated.get("raw_ad_copy")
                updated["has_ad_copy"] = bool(raw_copy is not None and str(raw_copy).strip() != "")
            if "raw_cta" not in updated and "cta" in updated:
                updated["raw_cta"] = updated["cta"]
            if "norm_cta" not in updated and "raw_cta" in updated:
                updated["norm_cta"] = normalize_matching_text(updated["raw_cta"])
            if "has_cta" not in updated:
                raw_cta = updated.get("raw_cta")
                updated["has_cta"] = bool(raw_cta is not None and str(raw_cta).strip() != "")
            if "raw_media_path" not in updated and "media_path" in updated:
                updated["raw_media_path"] = updated["media_path"] or ""
            return updated
        return data


class OutcomeReport(BaseModel):
    """Outcome or funnel snapshot with quality and reconciliation flags."""

    model_config = ConfigDict(from_attributes=True)

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    raw_measurement_definition: str | None = None
    norm_measurement_definition: str | None = None
    status: Literal["confirmed", "pending", "unavailable"] | None = None
    is_placeholder: bool = False
    is_partial_export: bool = False
    is_provisional_unreconciled: bool = False
    is_reconciled: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "raw_measurement_definition" not in updated and "measurement_definition" in updated:
                updated["raw_measurement_definition"] = updated["measurement_definition"]
            if "norm_measurement_definition" not in updated and "raw_measurement_definition" in updated:
                updated["norm_measurement_definition"] = normalize_matching_text(
                    updated["raw_measurement_definition"]
                )
            return updated
        return data


class SecondaryMetric(BaseModel):
    """Secondary metric snapshot with exact Decimal percentage."""

    model_config = ConfigDict(from_attributes=True)

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None
    rate_pct: Decimal | None = None
    status: Literal["confirmed", "pending", "unavailable"] | None = None
    meets_limit: bool | None = None

    @field_validator("rate_pct", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class AdLimit(BaseModel):
    """Ad-level spend or fulfillment constraint for a (scope_id, ad_id) pair."""

    model_config = ConfigDict(from_attributes=True)

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    raw_reason: str
    norm_reason: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "raw_reason" not in updated and "reason" in updated:
                updated["raw_reason"] = updated["reason"]
            if "norm_reason" not in updated and "raw_reason" in updated:
                updated["norm_reason"] = (
                    normalize_matching_text(updated["raw_reason"]) or updated["raw_reason"]
                )
            return updated
        return data

    @field_validator("max_spend_usd", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class ABTestArm(BaseModel):
    """Single arm inside an A/B comparison, possibly spanning multiple deliveries."""

    model_config = ConfigDict(from_attributes=True)

    comparison_id: str
    arm_id: str
    delivery_ids: list[str] = Field(default_factory=list)
    raw_assignment_method: str
    norm_assignment_method: str
    raw_assignment_methods: list[str] = Field(default_factory=list)
    norm_assignment_methods: list[str] = Field(default_factory=list)
    raw_changed_element: str
    norm_changed_element: str
    raw_held_fixed: str
    norm_held_fixed: str
    reported_on: str
    per_delivery_metadata: list[dict[str, str]] = Field(default_factory=list)
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"] | None = None
    pooling_reason: str | None = None

    @model_validator(mode="after")
    def _populate_method_lists(self) -> ABTestArm:
        if not self.raw_assignment_methods and self.raw_assignment_method:
            self.raw_assignment_methods = [self.raw_assignment_method]
        if not self.norm_assignment_methods and self.norm_assignment_method:
            self.norm_assignment_methods = [self.norm_assignment_method]
        return self

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "delivery_ids" not in updated and "delivery_id" in updated:
                updated["delivery_ids"] = [updated["delivery_id"]]
            for raw_k, norm_k, alias_k in (
                ("raw_assignment_method", "norm_assignment_method", "assignment_method"),
                ("raw_changed_element", "norm_changed_element", "changed_element"),
                ("raw_held_fixed", "norm_held_fixed", "held_fixed"),
            ):
                if raw_k not in updated and alias_k in updated:
                    updated[raw_k] = updated[alias_k]
                if norm_k not in updated and raw_k in updated:
                    updated[norm_k] = normalize_matching_text(updated[raw_k]) or updated[raw_k]
            return updated
        return data


class ABTest(BaseModel):
    """Completed A/B comparison grouping all arms under one comparison_id."""

    model_config = ConfigDict(from_attributes=True)

    comparison_id: str
    reported_on: str
    arms: list[ABTestArm] = Field(default_factory=list)
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"] | None = None
    pooling_reason: str | None = None


class VideoSegmentMetric(BaseModel):
    """Timestamped video segment playback retention and CTA click metrics."""

    model_config = ConfigDict(from_attributes=True)

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    reported_on: str
    timestamp_label: str | None = None
    retention_pct: Decimal | None = None
    cta_clicks_per_100_playbacks: Decimal | None = None

    @field_validator("retention_pct", "cta_clicks_per_100_playbacks", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: Any, info: Any) -> Decimal | None:
        return _coerce_optional_decimal(value, info.field_name)


class CampaignRule(BaseModel):
    """Structured campaign constraint, financial rule, or timing requirement."""

    model_config = ConfigDict(from_attributes=True)

    rule_id: str
    case_id: str | None = None
    campaign_id: str | None = None
    source_id: str
    rule_type: Literal[
        "objective",
        "secondary_limit",
        "financial_formula",
        "timing_settlement",
        "scope_cap",
        "ad_limit",
        "shared_cap",
        "indivisible_block",
        "fixed_bundle",
        "test_slot",
        "approval",
        "other",
    ]
    description: str
    effective_on: str | None = None
    reported_on: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    strict: bool = True


class EvidenceRecord(BaseModel):
    """Traceable provenance record backing claims, metrics, or exclusions."""

    model_config = ConfigDict(from_attributes=True)

    source_id: str
    record_type: Literal[
        "request",
        "brief",
        "scope",
        "delivery",
        "advertisement",
        "media_asset",
        "outcome_report",
        "secondary_metric",
        "ad_limit",
        "ab_test",
        "video_segment",
        "creative_analysis",
        "rule",
        "calculation",
    ]
    detail: str
    as_of_valid: bool = True
    reported_on: str | None = None
    effective_on: str | None = None
    included: bool = True
    exclusion_reason: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class Allocation(BaseModel):
    """Single recommended placement budget allocation."""

    model_config = ConfigDict(from_attributes=True)

    ad_variant_id: str
    scope_id: str
    allocation_usd: Decimal
    scope_details: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_output_shape(cls, data: Any) -> Any:
        if isinstance(data, dict) and "scope_id" not in data and isinstance(data.get("scope"), dict):
            updated = dict(data)
            scope_obj = dict(updated["scope"])
            scope_id = scope_obj.pop("scope_id", None)
            if not isinstance(scope_id, str) or not scope_id.strip():
                raise ValueError("Allocation.scope must include non-empty 'scope_id'")
            updated["scope_id"] = scope_id
            if scope_obj and "scope_details" not in updated:
                updated["scope_details"] = {str(k): str(v) for k, v in scope_obj.items()}
            return updated
        return data

    @field_validator("allocation_usd", mode="before")
    @classmethod
    def _val_req_dec(cls, value: Any, info: Any) -> Decimal:
        return _coerce_required_decimal(value, info.field_name)

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize to challenge output.csv allocations_json object contract."""
        scope_payload: dict[str, str] = {"scope_id": self.scope_id, **self.scope_details}
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": scope_payload,
            "allocation_usd": _decimal_to_json_number(self.allocation_usd),
        }


class ValidationResult(BaseModel):
    """Outcome of the deterministic multi-gate DecisionValidator."""

    model_config = ConfigDict(from_attributes=True)

    valid: bool
    gate_results: dict[str, bool] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checked_source_ids: list[str] = Field(default_factory=list)
    repaired: bool = False


class Decision(BaseModel):
    """Complete structured decision for a scored or sample campaign request."""

    model_config = ConfigDict(from_attributes=True)

    case_id: str
    status: Literal["COMPLETED", "NEEDS_CLARIFICATION", "FAILED"] = "COMPLETED"
    allocations: list[Allocation] = Field(default_factory=list)
    unallocated_budget_usd: Decimal
    decision_metrics: list[dict[str, Any]] = Field(default_factory=list)
    creative_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    comparisons: list[dict[str, Any]] = Field(default_factory=list)
    evidence_refs: list[EvidenceRecord] = Field(default_factory=list)
    rationale: str
    validation: ValidationResult | None = None

    @field_validator("unallocated_budget_usd", mode="before")
    @classmethod
    def _val_req_dec(cls, value: Any, info: Any) -> Decimal:
        return _coerce_required_decimal(value, info.field_name)
