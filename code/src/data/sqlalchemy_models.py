"""SQLAlchemy 2.0 ORM mappings over .data_cache/normalized.sqlite and repository accessors."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import Integer, Text, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, selectinload
from sqlalchemy.pool import NullPool
from sqlalchemy.types import TypeDecorator

from data_foundation.ingestion import sync_dataset
from data_foundation.normalizer import to_decimal
from src.config import get_settings
from src.data.canonical_models import (
    ABTest,
    ABTestArm,
    AdLimit,
    Advertisement,
    CampaignBrief,
    CaseScope,
    Delivery,
    MarketingRequest,
    MediaAsset,
    OutcomeReport,
    SecondaryMetric,
    VideoSegmentMetric,
)


class DecimalText(TypeDecorator[Decimal]):
    """Store exact Decimal values as TEXT in SQLite without float coercion."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: Decimal | str | int | None, dialect: Any) -> str | None:
        if value is None:
            return None
        dec = to_decimal(value, field_name="sqlalchemy_decimal")
        return str(dec) if dec is not None else None

    def process_result_value(self, value: str | None, dialect: Any) -> Decimal | None:
        return to_decimal(value, field_name="sqlalchemy_decimal")


class Base(DeclarativeBase):
    """Declarative base for normalized.sqlite tables."""


class RequestRow(Base):
    __tablename__ = "requests"

    case_id: Mapped[str] = mapped_column(Text, primary_key=True)
    dataset_split: Mapped[str] = mapped_column(Text, nullable=False)
    campaign_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    raw_question: Mapped[str] = mapped_column(Text, nullable=False)
    norm_question: Mapped[str] = mapped_column(Text, nullable=False)
    as_of: Mapped[str] = mapped_column(Text, nullable=False)
    decision_deadline: Mapped[str] = mapped_column(Text, nullable=False)
    budget_usd: Mapped[Decimal] = mapped_column(DecimalText, nullable=False)
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    success_event: Mapped[str] = mapped_column(Text, nullable=False)
    outcome_value_usd: Mapped[Decimal | None] = mapped_column(DecimalText, nullable=True)
    incentive_cost_usd: Mapped[Decimal | None] = mapped_column(DecimalText, nullable=True)
    secondary_metric: Mapped[str] = mapped_column(Text, nullable=False)
    secondary_operator: Mapped[str] = mapped_column(Text, nullable=False)
    secondary_limit_pct: Mapped[Decimal] = mapped_column(DecimalText, nullable=False)


class SampleOutputRow(Base):
    __tablename__ = "sample_outputs"

    case_id: Mapped[str] = mapped_column(Text, primary_key=True)
    allocations_json: Mapped[str] = mapped_column(Text, nullable=False)
    unallocated_budget_usd: Mapped[str] = mapped_column(Text, nullable=False)
    decision_metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    creative_recommendations_json: Mapped[str] = mapped_column(Text, nullable=False)
    comparisons_json: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_refs_json: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)


class CampaignBriefRow(Base):
    __tablename__ = "campaign_briefs"

    campaign_id: Mapped[str] = mapped_column(Text, primary_key=True)
    brief_file: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    about: Mapped[str] = mapped_column(Text, nullable=False)
    primary_metric_text: Mapped[str] = mapped_column(Text, nullable=False)
    qualifying_outcome_text: Mapped[str] = mapped_column(Text, nullable=False)
    total_budget_text: Mapped[str] = mapped_column(Text, nullable=False)
    total_budget_usd: Mapped[Decimal | None] = mapped_column(DecimalText, nullable=True)
    testing_allowance_text: Mapped[str] = mapped_column(Text, nullable=False)
    testing_allowance_usd: Mapped[Decimal | None] = mapped_column(DecimalText, nullable=True)
    decision_deadline_text: Mapped[str] = mapped_column(Text, nullable=False)
    raw_markdown: Mapped[str] = mapped_column(Text, nullable=False)


class AdvertisementRow(Base):
    __tablename__ = "ads"

    ad_id: Mapped[str] = mapped_column(Text, primary_key=True)
    campaign_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    ad_source: Mapped[str] = mapped_column(Text, nullable=False)
    raw_brand: Mapped[str] = mapped_column(Text, nullable=False)
    norm_brand: Mapped[str] = mapped_column(Text, nullable=False)
    raw_ad_copy: Mapped[str | None] = mapped_column(Text, nullable=True)
    norm_ad_copy: Mapped[str | None] = mapped_column(Text, nullable=True)
    has_ad_copy: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_cta: Mapped[str | None] = mapped_column(Text, nullable=True)
    norm_cta: Mapped[str | None] = mapped_column(Text, nullable=True)
    has_cta: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_media_path: Mapped[str] = mapped_column(Text, nullable=False)
    media_status: Mapped[str] = mapped_column(Text, nullable=False)
    is_carousel: Mapped[int] = mapped_column(Integer, nullable=False)

    media_assets: Mapped[list[AdMediaRow]] = relationship(
        "AdMediaRow",
        primaryjoin="AdvertisementRow.ad_id == foreign(AdMediaRow.ad_id)",
        order_by="AdMediaRow.carousel_index",
        viewonly=True,
    )


class AdMediaRow(Base):
    __tablename__ = "ad_media"

    ad_id: Mapped[str] = mapped_column(Text, primary_key=True)
    carousel_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    raw_path: Mapped[str] = mapped_column(Text, nullable=False)
    norm_path: Mapped[str] = mapped_column(Text, nullable=False)
    media_type: Mapped[str] = mapped_column(Text, nullable=False)
    path_safe: Mapped[int] = mapped_column(Integer, nullable=False)
    exists_on_disk: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class CaseScopeRow(Base):
    __tablename__ = "case_scopes"

    scope_id: Mapped[str] = mapped_column(Text, primary_key=True)
    case_id: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    country: Mapped[str] = mapped_column(Text, nullable=False)
    raw_region: Mapped[str | None] = mapped_column(Text, nullable=True)
    norm_region: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_audience: Mapped[str] = mapped_column(Text, nullable=False)
    norm_audience: Mapped[str] = mapped_column(Text, nullable=False)
    platform: Mapped[str] = mapped_column(Text, nullable=False)
    channel: Mapped[str] = mapped_column(Text, nullable=False)
    device: Mapped[str | None] = mapped_column(Text, nullable=True)
    os: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_language: Mapped[str | None] = mapped_column(Text, nullable=True)
    norm_language: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_age_band: Mapped[str | None] = mapped_column(Text, nullable=True)
    norm_age_band: Mapped[str | None] = mapped_column(Text, nullable=True)
    eligible: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_spend_usd: Mapped[Decimal | None] = mapped_column(DecimalText, nullable=True)


class DeliveryRow(Base):
    __tablename__ = "deliveries"

    delivery_id: Mapped[str] = mapped_column(Text, primary_key=True)
    scope_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    ad_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    delivery_date: Mapped[str] = mapped_column(Text, nullable=False)
    impressions: Mapped[int] = mapped_column(Integer, nullable=False)
    clicks: Mapped[int] = mapped_column(Integer, nullable=False)
    interactions: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_starts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spend_usd: Mapped[Decimal] = mapped_column(DecimalText, nullable=False)


class AdLimitRow(Base):
    __tablename__ = "ad_limits"

    limit_id: Mapped[str] = mapped_column(Text, primary_key=True)
    scope_id: Mapped[str] = mapped_column(Text, nullable=False)
    ad_id: Mapped[str] = mapped_column(Text, nullable=False)
    max_spend_usd: Mapped[Decimal | None] = mapped_column(DecimalText, nullable=True)
    remaining_capacity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    effective_on: Mapped[str] = mapped_column(Text, nullable=False)
    reported_on: Mapped[str] = mapped_column(Text, nullable=False)
    raw_reason: Mapped[str] = mapped_column(Text, nullable=False)
    norm_reason: Mapped[str] = mapped_column(Text, nullable=False)


class OutcomeReportRow(Base):
    __tablename__ = "outcome_reports"

    report_id: Mapped[str] = mapped_column(Text, primary_key=True)
    delivery_id: Mapped[str] = mapped_column(Text, nullable=False)
    event: Mapped[str] = mapped_column(Text, nullable=False)
    stage: Mapped[str] = mapped_column(Text, nullable=False)
    count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reported_on: Mapped[str] = mapped_column(Text, nullable=False)
    settles_on: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_measurement_definition: Mapped[str | None] = mapped_column(Text, nullable=True)
    norm_measurement_definition: Mapped[str | None] = mapped_column(Text, nullable=True)


class SecondaryReportRow(Base):
    __tablename__ = "secondary_reports"

    report_id: Mapped[str] = mapped_column(Text, primary_key=True)
    delivery_id: Mapped[str] = mapped_column(Text, nullable=False)
    metric: Mapped[str] = mapped_column(Text, nullable=False)
    numerator: Mapped[int | None] = mapped_column(Integer, nullable=True)
    denominator: Mapped[int | None] = mapped_column(Integer, nullable=True)
    window_days: Mapped[int] = mapped_column(Integer, nullable=False)
    reported_on: Mapped[str] = mapped_column(Text, nullable=False)
    settles_on: Mapped[str | None] = mapped_column(Text, nullable=True)


class ABTestRow(Base):
    __tablename__ = "ab_tests"

    comparison_id: Mapped[str] = mapped_column(Text, primary_key=True)
    arm_id: Mapped[str] = mapped_column(Text, primary_key=True)
    delivery_id: Mapped[str] = mapped_column(Text, primary_key=True, index=True)
    raw_assignment_method: Mapped[str] = mapped_column(Text, nullable=False)
    norm_assignment_method: Mapped[str] = mapped_column(Text, nullable=False)
    raw_changed_element: Mapped[str] = mapped_column(Text, nullable=False)
    norm_changed_element: Mapped[str] = mapped_column(Text, nullable=False)
    raw_held_fixed: Mapped[str] = mapped_column(Text, nullable=False)
    norm_held_fixed: Mapped[str] = mapped_column(Text, nullable=False)
    reported_on: Mapped[str] = mapped_column(Text, nullable=False)


class VideoSegmentMetricRow(Base):
    __tablename__ = "video_segment_metrics"

    segment_report_id: Mapped[str] = mapped_column(Text, primary_key=True)
    delivery_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    segment_start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    segment_end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    playbacks_at_start: Mapped[int] = mapped_column(Integer, nullable=False)
    playbacks_at_end: Mapped[int] = mapped_column(Integer, nullable=False)
    cta_clicks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reported_on: Mapped[str] = mapped_column(Text, nullable=False)


class MediaFileRow(Base):
    __tablename__ = "media_files"

    rel_path: Mapped[str] = mapped_column(Text, primary_key=True)
    media_type: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)


def _ad_from_row(row: AdvertisementRow) -> Advertisement:
    return Advertisement(
        ad_id=row.ad_id,
        campaign_id=row.campaign_id,
        ad_source=row.ad_source,  # type: ignore[arg-type]
        raw_brand=row.raw_brand,
        norm_brand=row.norm_brand,
        raw_ad_copy=row.raw_ad_copy,
        norm_ad_copy=row.norm_ad_copy,
        has_ad_copy=bool(row.has_ad_copy),
        raw_cta=row.raw_cta,
        norm_cta=row.norm_cta,
        has_cta=bool(row.has_cta),
        raw_media_path=row.raw_media_path,
        media_status=row.media_status,  # type: ignore[arg-type]
        is_carousel=bool(row.is_carousel),
        media_assets=[MediaAsset.model_validate(m) for m in row.media_assets],
    )


class SQLAlchemyRepository:
    """Typed read repository over normalized.sqlite using SQLAlchemy 2.0 sessions."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        dataset_dir: Path | None = None,
        cache_dir: Path | None = None,
        auto_sync: bool = False,
    ) -> None:
        settings = get_settings()
        resolved_cache = cache_dir or (db_path.parent if db_path else settings.cache_dir)
        resolved_db = db_path or (resolved_cache / "normalized.sqlite")
        resolved_dataset = dataset_dir or settings.dataset_dir

        if auto_sync or not resolved_db.is_file():
            sync_dataset(dataset_dir=resolved_dataset, cache_dir=resolved_cache)

        if not resolved_db.is_file():
            raise FileNotFoundError(f"Normalized SQLite database not found: {resolved_db}")

        self.db_path = resolved_db
        self.engine: Engine = create_engine(
            f"sqlite:///{resolved_db.as_posix()}",
            future=True,
            poolclass=NullPool,
        )

    def __enter__(self) -> SQLAlchemyRepository:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.dispose()

    def dispose(self) -> None:
        self.engine.dispose()

    @contextmanager
    def session(self) -> Iterator[Session]:
        with Session(self.engine, expire_on_commit=False) as sess:
            yield sess

    def get_request(self, case_id: str) -> MarketingRequest:
        with self.session() as sess:
            row = sess.get(RequestRow, case_id)
            if row is None:
                raise KeyError(f"Unknown case_id: {case_id}")
            return MarketingRequest.model_validate(row)

    def list_requests(self, dataset_split: str | None = None) -> list[MarketingRequest]:
        with self.session() as sess:
            stmt = select(RequestRow).order_by(RequestRow.case_id)
            if dataset_split is not None:
                stmt = stmt.where(RequestRow.dataset_split == dataset_split)
            rows = sess.scalars(stmt).all()
            return [MarketingRequest.model_validate(r) for r in rows]

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        with self.session() as sess:
            row = sess.get(CampaignBriefRow, campaign_id)
            if row is None:
                raise KeyError(f"Unknown campaign_id: {campaign_id}")
            return CampaignBrief.model_validate(row)

    def get_case_scopes(self, case_id: str) -> list[CaseScope]:
        with self.session() as sess:
            stmt = (
                select(CaseScopeRow)
                .where(CaseScopeRow.case_id == case_id)
                .order_by(CaseScopeRow.scope_id)
            )
            rows = sess.scalars(stmt).all()
            return [CaseScope.model_validate(r) for r in rows]

    def get_peer_scopes(self, campaign_id: str) -> list[CaseScope]:
        with self.session() as sess:
            stmt = (
                select(CaseScopeRow)
                .join(DeliveryRow, DeliveryRow.scope_id == CaseScopeRow.scope_id)
                .join(AdvertisementRow, AdvertisementRow.ad_id == DeliveryRow.ad_id)
                .where(
                    CaseScopeRow.case_id.is_(None),
                    AdvertisementRow.campaign_id == campaign_id,
                    AdvertisementRow.ad_source == "peer",
                )
                .distinct()
                .order_by(CaseScopeRow.scope_id)
            )
            rows = sess.scalars(stmt).all()
            return [CaseScope.model_validate(r) for r in rows]

    def get_ad(self, ad_id: str) -> Advertisement:
        with self.session() as sess:
            stmt = (
                select(AdvertisementRow)
                .options(selectinload(AdvertisementRow.media_assets))
                .where(AdvertisementRow.ad_id == ad_id)
            )
            row = sess.scalars(stmt).one_or_none()
            if row is None:
                raise KeyError(f"Unknown ad_id: {ad_id}")
            return _ad_from_row(row)

    def get_campaign_ads(self, campaign_id: str) -> list[Advertisement]:
        with self.session() as sess:
            stmt = (
                select(AdvertisementRow)
                .options(selectinload(AdvertisementRow.media_assets))
                .where(AdvertisementRow.campaign_id == campaign_id)
                .order_by(AdvertisementRow.ad_id)
            )
            rows = sess.scalars(stmt).all()
            return [_ad_from_row(r) for r in rows]

    def get_deliveries_for_scopes(self, scope_ids: Sequence[str]) -> list[Delivery]:
        if not scope_ids:
            return []
        with self.session() as sess:
            stmt = (
                select(DeliveryRow)
                .where(DeliveryRow.scope_id.in_(list(scope_ids)))
                .order_by(DeliveryRow.delivery_id)
            )
            rows = sess.scalars(stmt).all()
            return [Delivery.model_validate(r) for r in rows]

    def get_deliveries_for_case(self, case_id: str) -> list[Delivery]:
        with self.session() as sess:
            stmt = (
                select(DeliveryRow)
                .join(CaseScopeRow, CaseScopeRow.scope_id == DeliveryRow.scope_id)
                .where(CaseScopeRow.case_id == case_id)
                .order_by(DeliveryRow.delivery_id)
            )
            rows = sess.scalars(stmt).all()
            return [Delivery.model_validate(r) for r in rows]

    def get_outcome_reports(self, delivery_ids: Sequence[str]) -> list[OutcomeReport]:
        if not delivery_ids:
            return []
        with self.session() as sess:
            stmt = (
                select(OutcomeReportRow)
                .where(OutcomeReportRow.delivery_id.in_(list(delivery_ids)))
                .order_by(OutcomeReportRow.reported_on, OutcomeReportRow.report_id)
            )
            rows = sess.scalars(stmt).all()
            return [OutcomeReport.model_validate(r) for r in rows]

    def get_secondary_metrics(self, delivery_ids: Sequence[str]) -> list[SecondaryMetric]:
        if not delivery_ids:
            return []
        with self.session() as sess:
            stmt = (
                select(SecondaryReportRow)
                .where(SecondaryReportRow.delivery_id.in_(list(delivery_ids)))
                .order_by(SecondaryReportRow.reported_on, SecondaryReportRow.report_id)
            )
            rows = sess.scalars(stmt).all()
            return [SecondaryMetric.model_validate(r) for r in rows]

    def get_ad_limits(self, scope_ids: Sequence[str]) -> list[AdLimit]:
        if not scope_ids:
            return []
        with self.session() as sess:
            stmt = (
                select(AdLimitRow)
                .where(AdLimitRow.scope_id.in_(list(scope_ids)))
                .order_by(AdLimitRow.effective_on, AdLimitRow.reported_on, AdLimitRow.limit_id)
            )
            rows = sess.scalars(stmt).all()
            return [AdLimit.model_validate(r) for r in rows]

    def get_ab_tests(self, delivery_ids: Sequence[str]) -> list[ABTest]:
        if not delivery_ids:
            return []
        with self.session() as sess:
            comp_ids = list(
                sess.scalars(
                    select(ABTestRow.comparison_id)
                    .where(ABTestRow.delivery_id.in_(list(delivery_ids)))
                    .distinct()
                ).all()
            )
            if not comp_ids:
                return []
            rows = sess.scalars(
                select(ABTestRow)
                .where(ABTestRow.comparison_id.in_(comp_ids))
                .order_by(ABTestRow.comparison_id, ABTestRow.arm_id, ABTestRow.delivery_id)
            ).all()

        by_comp: dict[str, list[ABTestRow]] = defaultdict(list)
        for row in rows:
            by_comp[row.comparison_id].append(row)

        tests: list[ABTest] = []
        for comp_id, comp_rows in sorted(by_comp.items()):
            by_arm: dict[str, list[ABTestRow]] = defaultdict(list)
            for row in comp_rows:
                by_arm[row.arm_id].append(row)

            arms: list[ABTestArm] = []
            for arm_id, arm_rows in sorted(by_arm.items()):
                def _merge_distinct(values: list[str]) -> str:
                    unique = [v for v in dict.fromkeys(values) if v]
                    return " | ".join(unique) if unique else ""

                arms.append(
                    ABTestArm(
                        comparison_id=comp_id,
                        arm_id=arm_id,
                        delivery_ids=[r.delivery_id for r in arm_rows],
                        raw_assignment_method=_merge_distinct(
                            [r.raw_assignment_method for r in arm_rows]
                        ),
                        norm_assignment_method=_merge_distinct(
                            [r.norm_assignment_method for r in arm_rows]
                        ),
                        raw_assignment_methods=[r.raw_assignment_method for r in arm_rows],
                        norm_assignment_methods=[r.norm_assignment_method for r in arm_rows],
                        raw_changed_element=_merge_distinct(
                            [r.raw_changed_element for r in arm_rows]
                        ),
                        norm_changed_element=_merge_distinct(
                            [r.norm_changed_element for r in arm_rows]
                        ),
                        raw_held_fixed=_merge_distinct([r.raw_held_fixed for r in arm_rows]),
                        norm_held_fixed=_merge_distinct([r.norm_held_fixed for r in arm_rows]),
                        reported_on=max(r.reported_on for r in arm_rows),
                        per_delivery_metadata=[
                            {
                                "delivery_id": r.delivery_id,
                                "raw_assignment_method": r.raw_assignment_method,
                                "norm_assignment_method": r.norm_assignment_method,
                                "raw_changed_element": r.raw_changed_element,
                                "norm_changed_element": r.norm_changed_element,
                                "raw_held_fixed": r.raw_held_fixed,
                                "norm_held_fixed": r.norm_held_fixed,
                                "reported_on": r.reported_on,
                            }
                            for r in arm_rows
                        ],
                    )
                )
            tests.append(
                ABTest(
                    comparison_id=comp_id,
                    reported_on=max(r.reported_on for r in comp_rows),
                    arms=arms,
                )
            )
        return tests

    def get_video_segment_metrics(self, delivery_ids: Sequence[str]) -> list[VideoSegmentMetric]:
        if not delivery_ids:
            return []
        with self.session() as sess:
            stmt = (
                select(VideoSegmentMetricRow)
                .where(VideoSegmentMetricRow.delivery_id.in_(list(delivery_ids)))
                .order_by(VideoSegmentMetricRow.delivery_id, VideoSegmentMetricRow.segment_start_ms)
            )
            rows = sess.scalars(stmt).all()
            return [VideoSegmentMetric.model_validate(r) for r in rows]

    def get_sample_output(self, case_id: str) -> dict[str, Any] | None:
        with self.session() as sess:
            row = sess.get(SampleOutputRow, case_id)
            if row is None:
                return None
            return {
                "case_id": row.case_id,
                "allocations": json.loads(row.allocations_json),
                "unallocated_budget_usd": row.unallocated_budget_usd,
                "decision_metrics": json.loads(row.decision_metrics_json),
                "creative_recommendations": json.loads(row.creative_recommendations_json),
                "comparisons": json.loads(row.comparisons_json),
                "evidence_refs": json.loads(row.evidence_refs_json),
                "rationale": row.rationale,
            }
