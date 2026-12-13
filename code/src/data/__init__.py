"""Canonical Pydantic entities, SQLAlchemy/Pandas accessors, temporal audit, and quality reports."""

from __future__ import annotations

from src.data.canonical_models import (
    ABTest,
    ABTestArm,
    AdLimit,
    Advertisement,
    Allocation,
    CampaignBrief,
    CampaignRule,
    CaseScope,
    Decision,
    Delivery,
    EvidenceRecord,
    MarketingRequest,
    MediaAsset,
    OutcomeReport,
    SecondaryMetric,
    ValidationResult,
    VideoSegmentMetric,
)
from src.data.pandas_loader import ALLOWED_TABLES, PandasAnalyticsLoader
from src.data.quality_report import DataQualityReport, QualityRuleSummary, build_data_quality_report
from src.data.sqlalchemy_models import Base, DecimalText, SQLAlchemyRepository
from src.data.temporal_audit import (
    AdLimitResolutionResult,
    CaseTemporalAudit,
    OutcomeResolutionResult,
    ReportVersionResolver,
    RowAuditDecision,
    SecondaryResolutionResult,
    to_evidence_records,
)

__all__ = [
    "ABTest",
    "ABTestArm",
    "ALLOWED_TABLES",
    "AdLimit",
    "AdLimitResolutionResult",
    "Advertisement",
    "Allocation",
    "Base",
    "CampaignBrief",
    "CampaignRule",
    "CaseScope",
    "CaseTemporalAudit",
    "DataQualityReport",
    "DecimalText",
    "Decision",
    "Delivery",
    "EvidenceRecord",
    "MarketingRequest",
    "MediaAsset",
    "OutcomeReport",
    "OutcomeResolutionResult",
    "PandasAnalyticsLoader",
    "QualityRuleSummary",
    "ReportVersionResolver",
    "RowAuditDecision",
    "SQLAlchemyRepository",
    "SecondaryMetric",
    "SecondaryResolutionResult",
    "ValidationResult",
    "VideoSegmentMetric",
    "build_data_quality_report",
    "to_evidence_records",
]
