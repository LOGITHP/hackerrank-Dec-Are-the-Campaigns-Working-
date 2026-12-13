"""Structured Pydantic v2 schemas for the deterministic Data Foundation."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DualText(BaseModel):
    """Preserves raw source wording while offering normalized matching text."""

    model_config = ConfigDict(frozen=True)

    raw: str | None = None
    normalized: str | None = None


class MediaAssetRecord(BaseModel):
    """Single validated image or video asset belonging to an ad."""

    model_config = ConfigDict(frozen=True)

    carousel_index: int
    raw_path: str
    norm_path: str
    media_type: Literal["image", "video", "unknown"]
    path_safe: bool
    exists: bool
    file_size_bytes: int | None = None
    error: str | None = None


class SyncDatasetReport(BaseModel):
    """Outcome of incremental startup ingestion & normalization check."""

    status: Literal["skipped_unchanged", "incremental_update", "full_build"]
    cache_dir: str
    normalized_db_path: str
    manifest_path: str
    checked_files: int
    reprocessed_sources: list[str] = Field(default_factory=list)
    skipped_sources: list[str] = Field(default_factory=list)
    removed_sources: list[str] = Field(default_factory=list)
    schema_validation_passed: bool
    media_validation_summary: dict[str, int] = Field(default_factory=dict)
    duration_ms: float
    timestamp: str


class AuditEvent(BaseModel):
    """Deterministic audit record explaining filtering, resolution, or anomalies."""

    stage: str
    severity: Literal["info", "warning", "error"] = "info"
    code: str
    message: str
    source_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CampaignBrief(BaseModel):
    """Parsed campaign brief with raw Markdown preserved."""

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


class RequestRecord(BaseModel):
    """Normalized marketing request with raw and parsed values."""

    case_id: str
    dataset_split: Literal["scored", "sample"]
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


class AdCreativeRecord(BaseModel):
    """Normalized ad catalog record preserving raw copy/CTA and split media."""

    ad_id: str
    campaign_id: str
    ad_source: Literal["campaign", "peer"]
    raw_brand: str
    norm_brand: str
    raw_ad_copy: str | None = None
    norm_ad_copy: str | None = None
    has_ad_copy: bool
    raw_cta: str | None = None
    norm_cta: str | None = None
    has_cta: bool
    raw_media_path: str
    media_status: Literal["present", "empty_text_only", "missing_or_invalid"]
    is_carousel: bool
    media_assets: list[MediaAssetRecord] = Field(default_factory=list)


class ResolvedScopeRecord(BaseModel):
    """Scope record with normalized categoricals, collision info, and spend cap."""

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
    scope_max_spend_usd: Decimal | None = None
    effective_scope_cap_usd: Decimal | None = None
    has_market_collision: bool = False
    collision_scope_ids: list[str] = Field(default_factory=list)


class ActiveAdLimitRecord(BaseModel):
    """Active or upcoming ad_limit record with parsed constraints."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    raw_reason: str
    norm_reason: str
    is_effective_at_cutoff: bool
    is_indivisible_block: bool = False
    indivisible_block_price_usd: Decimal | None = None
    signed_contribution_per_order_usd: Decimal | None = None
    capacity_status: Literal[
        "active_cap",
        "zero_cap_blocked",
        "upcoming_not_effective",
        "future_reported_excluded",
    ]


class OutcomeSnapshotRecord(BaseModel):
    """Resolved outcome or funnel snapshot with quality classification."""

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    raw_measurement_definition: str | None = None
    norm_measurement_definition: str | None = None
    status: Literal["confirmed", "pending", "unavailable"]
    settles_by_deadline: bool | None = None
    is_placeholder: bool = False
    is_partial_export: bool = False
    is_provisional_unreconciled: bool = False
    is_reconciled: bool = False
    quality_warnings: list[str] = Field(default_factory=list)
    superseded_report_ids: list[str] = Field(default_factory=list)


class SecondarySnapshotRecord(BaseModel):
    """Resolved secondary metric snapshot with exact Decimal percentage."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    rate_pct: Decimal | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None
    status: Literal["confirmed", "pending", "unavailable"]
    meets_limit: bool | None = None
    settles_by_deadline: bool | None = None
    superseded_report_ids: list[str] = Field(default_factory=list)


class VideoSegmentRecord(BaseModel):
    """Video segment playback and CTA click metrics."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    timestamp_label: str
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    cta_clicks_per_100_playbacks: Decimal | None = None
    retention_pct: Decimal | None = None
    reported_on: str


class DeliveryEvidenceRecord(BaseModel):
    """Complete deterministic evidence for one (scope_id, ad_id, delivery_id)."""

    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    ctr_pct: Decimal | None = None
    spend_usd: Decimal
    ad: AdCreativeRecord
    target_outcome: OutcomeSnapshotRecord | None = None
    funnel_snapshots: list[OutcomeSnapshotRecord] = Field(default_factory=list)
    other_outcome_snapshots: list[OutcomeSnapshotRecord] = Field(default_factory=list)
    target_secondary: SecondarySnapshotRecord | None = None
    other_secondary_snapshots: list[SecondarySnapshotRecord] = Field(default_factory=list)
    video_segments: list[VideoSegmentRecord] = Field(default_factory=list)
    active_ad_limit: ActiveAdLimitRecord | None = None
    upcoming_ad_limits: list[ActiveAdLimitRecord] = Field(default_factory=list)


class VariantScopeSummary(BaseModel):
    """Deterministic capacity, eligibility, and metric summary per (scope_id, ad_id)."""

    scope_id: str
    ad_id: str
    delivery_ids: list[str]
    delivery_count: int
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"]
    pooling_reason: str | None = None
    eligible_scope: bool
    bookable: bool
    non_bookable_reasons: list[str] = Field(default_factory=list)
    effective_max_spend_usd: Decimal
    is_indivisible_block: bool = False
    indivisible_block_price_usd: Decimal | None = None
    remaining_capacity: int | None = None
    total_spend_usd: Decimal | None = None
    total_qualifying_outcomes: int | None = None
    primary_metric_name: str
    primary_metric_value: Decimal | None = None
    primary_metric_unit: str
    primary_status: Literal["confirmed", "pending", "unavailable"]
    secondary_metric_name: str
    secondary_metric_value_pct: Decimal | None = None
    secondary_status: Literal["confirmed", "pending", "unavailable"]
    secondary_meets_limit: bool | None = None
    unit_value_used_usd: Decimal | None = None
    incentive_cost_used_usd: Decimal | None = None
    projected_outcomes_at_budget: int | None = None
    projected_net_value_at_budget_usd: Decimal | None = None


class ABTestArmSummary(BaseModel):
    """Resolved arm summary for an A/B comparison."""

    arm_id: str
    delivery_ids: list[str]
    ad_ids: list[str]
    scope_ids: list[str]
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"]
    pooling_reason: str | None = None
    raw_assignment_method: str
    norm_assignment_method: str
    raw_changed_element: str
    norm_changed_element: str
    raw_held_fixed: str
    norm_held_fixed: str
    total_spend_usd: Decimal | None = None
    qualifying_outcomes: int | None = None
    outcome_status: Literal["confirmed", "pending", "unavailable"]
    cost_per_outcome_usd: Decimal | None = None
    secondary_rate_pct: Decimal | None = None
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_status: Literal["confirmed", "pending", "unavailable"]
    secondary_meets_limit: bool | None = None


class ABComparisonRecord(BaseModel):
    """Completed A/B comparison visible by as_of."""

    comparison_id: str
    reported_on: str
    poolability_status: Literal["single_delivery", "poolable", "not_poolable"]
    pooling_reason: str | None = None
    arms: list[ABTestArmSummary] = Field(default_factory=list)


class TestSlotSpec(BaseModel):
    """Structured test slot capacity & schedule parsed from ad_limits.reason."""

    slot_name: str
    source_limit_id: str
    ad_id: str
    scope_id: str
    start_date_text: str | None = None
    media_per_arm_usd: Decimal | None = None
    total_test_cost_usd: Decimal | None = None
    setup_fee_usd: Decimal | None = None
    min_recipients_per_arm: int | None = None
    available_recipients_per_arm: int | None = None
    daily_assignments_per_arm: int | None = None
    review_days_after_delivery: int | None = None
    delivery_days_needed: int | None = None
    total_days_needed: int | None = None
    expected_result_date: str | None = None
    meets_recipient_capacity: bool | None = None
    fits_deadline: bool | None = None


class SharedAdCapSpec(BaseModel):
    """Shared spend cap across multiple ads with effective-date resolution."""

    ad_ids: list[str]
    effective_cap_usd: Decimal | None = None
    effective_on: str | None = None
    dated_caps: list[dict[str, str]] = Field(default_factory=list)


class FixedBookingComponent(BaseModel):
    """Single market/ad leg inside a fixed non-proratable media-plan option."""

    market_label: str
    ad_id: str
    spend_usd: Decimal
    qualifying_outcomes: int
    installs: int
    uninstalls: int


class FixedBookingOption(BaseModel):
    """Fixed indivisible media-plan option (cannot be prorated)."""

    option_name: str
    components: list[FixedBookingComponent] = Field(default_factory=list)
    total_spend_usd: Decimal
    total_qualifying_outcomes: int
    total_installs: int
    total_uninstalls: int
    overlaps_with: list[str] = Field(default_factory=list)


class QuestionInstructions(BaseModel):
    """Deterministic extraction of instructions embedded in question and ad_limits.reason."""

    per_ad_unit_value_usd: dict[str, Decimal] = Field(default_factory=dict)
    signed_terms_effective_on: str | None = None
    signed_contribution_per_order_usd: dict[str, Decimal] = Field(default_factory=dict)
    shared_ad_cap: SharedAdCapSpec | None = None
    fixed_booking_options: list[FixedBookingOption] = Field(default_factory=list)
    per_market_secondary_cap_pct: Decimal | None = None
    is_reservation_alternative_mode: bool = False
    reservation_rounding_rule: Literal["floor"] | None = None
    min_confirmed_outcomes_required: int | None = None
    test_media_per_arm_usd: Decimal | None = None
    test_setup_fee_usd: Decimal | None = None
    estimated_test_cost_usd: Decimal | None = None
    test_slot_specs: list[TestSlotSpec] = Field(default_factory=list)
    placement_approval_requirements: list[str] = Field(default_factory=list)
    requests_new_creative_or_brief: bool = False
    requests_ab_proposal: bool = False
    requests_video_timestamp_edit: bool = False
    referenced_delivery_ids: list[str] = Field(default_factory=list)
    referenced_ad_ids: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)


class CaseEvidencePackage(BaseModel):
    """Complete deterministic, validated evidence package handed to downstream nodes."""

    case_id: str
    as_of: str
    sync_status: str
    request: RequestRecord
    campaign_brief: CampaignBrief
    instructions: QuestionInstructions
    eligible_scopes: list[ResolvedScopeRecord] = Field(default_factory=list)
    ineligible_scopes: list[ResolvedScopeRecord] = Field(default_factory=list)
    peer_scopes: list[ResolvedScopeRecord] = Field(default_factory=list)
    deliveries: list[DeliveryEvidenceRecord] = Field(default_factory=list)
    variant_scope_summaries: list[VariantScopeSummary] = Field(default_factory=list)
    ab_comparisons: list[ABComparisonRecord] = Field(default_factory=list)
    peer_deliveries: list[DeliveryEvidenceRecord] = Field(default_factory=list)
    campaign_ads: list[AdCreativeRecord] = Field(default_factory=list)
    evidence_refs_index: dict[str, str] = Field(default_factory=dict)
    audit_trail: list[AuditEvent] = Field(default_factory=list)
