"""Configuration constants for the deterministic data foundation layer."""

from __future__ import annotations

from pathlib import Path

SCHEMA_VERSION = "1.0.0"
NORMALIZATION_VERSION = "1.0.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
CACHE_DIR = REPO_ROOT / ".data_cache"
NORMALIZED_DB_PATH = CACHE_DIR / "normalized.sqlite"
MANIFEST_PATH = CACHE_DIR / "manifest.json"
AUDIT_LOG_PATH = CACHE_DIR / "audit_log.jsonl"

CSV_FILES = (
    "marketing_requests.csv",
    "sample_marketing_requests.csv",
    "sample_output.csv",
)

SQLITE_FILES = (
    "ads.sqlite",
    "case_scopes.sqlite",
    "delivery_report.sqlite",
    "ad_limits.sqlite",
    "outcome_reports.sqlite",
    "secondary_reports.sqlite",
    "ab_tests.sqlite",
    "video_segment_metrics.sqlite",
)
