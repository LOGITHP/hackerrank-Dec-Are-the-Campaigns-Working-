"""Deterministic schema & invariant checks for raw dataset inputs."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .normalizer import is_valid_iso_date, to_decimal, to_int


class SchemaValidationError(ValueError):
    """Raised when a raw source CSV, SQLite table, or brief violates the contract."""


EXPECTED_CSV_COLUMNS: dict[str, tuple[str, ...]] = {
    "marketing_requests.csv": (
        "case_id",
        "campaign_id",
        "question",
        "as_of",
        "decision_deadline",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    ),
    "sample_marketing_requests.csv": (
        "case_id",
        "campaign_id",
        "question",
        "as_of",
        "decision_deadline",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    ),
    "sample_output.csv": (
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ),
}

EXPECTED_SQLITE_TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "ads.sqlite": (
        "ads",
        ("ad_id", "campaign_id", "ad_copy", "cta", "media_path", "ad_source", "brand"),
    ),
    "case_scopes.sqlite": (
        "case_scopes",
        (
            "scope_id",
            "case_id",
            "country",
            "region",
            "audience",
            "platform",
            "channel",
            "device",
            "os",
            "language",
            "age_band",
            "eligible",
            "max_spend_usd",
        ),
    ),
    "delivery_report.sqlite": (
        "delivery_report",
        (
            "delivery_id",
            "scope_id",
            "delivery_date",
            "impressions",
            "clicks",
            "interactions",
            "video_starts",
            "spend_usd",
            "ad_id",
        ),
    ),
    "ad_limits.sqlite": (
        "ad_limits",
        (
            "limit_id",
            "scope_id",
            "ad_id",
            "max_spend_usd",
            "remaining_capacity",
            "effective_on",
            "reported_on",
            "reason",
        ),
    ),
    "outcome_reports.sqlite": (
        "outcome_reports",
        (
            "report_id",
            "delivery_id",
            "event",
            "stage",
            "count",
            "reported_on",
            "settles_on",
            "measurement_definition",
        ),
    ),
    "secondary_reports.sqlite": (
        "secondary_reports",
        (
            "report_id",
            "delivery_id",
            "metric",
            "numerator",
            "denominator",
            "window_days",
            "reported_on",
            "settles_on",
        ),
    ),
    "ab_tests.sqlite": (
        "ab_tests",
        (
            "comparison_id",
            "arm_id",
            "delivery_id",
            "assignment_method",
            "changed_element",
            "held_fixed",
            "reported_on",
        ),
    ),
    "video_segment_metrics.sqlite": (
        "video_segment_metrics",
        (
            "segment_report_id",
            "delivery_id",
            "segment_start_ms",
            "segment_end_ms",
            "playbacks_at_start",
            "playbacks_at_end",
            "cta_clicks",
            "reported_on",
        ),
    ),
}

VALID_OBJECTIVES = {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
VALID_OPERATORS = {"<=", ">="}
VALID_AD_SOURCES = {"campaign", "peer"}
VALID_STAGES = {"funnel", "outcome"}


def validate_csv_header(filename: str, fieldnames: list[str] | None) -> None:
    """Validate CSV column order and completeness."""
    expected = EXPECTED_CSV_COLUMNS[filename]
    if tuple(fieldnames or ()) != expected:
        raise SchemaValidationError(
            f"Unexpected header in {filename}: got {fieldnames}, expected {list(expected)}"
        )


def validate_sqlite_schema(db_name: str, db_path: Path) -> None:
    """Validate SQLite table and column names."""
    if not db_path.is_file():
        raise SchemaValidationError(f"Missing SQLite database: {db_path}")
    table_name, expected_cols = EXPECTED_SQLITE_TABLES[db_name]
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cols = [row[1] for row in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()]
    finally:
        conn.close()
    if tuple(cols) != expected_cols:
        raise SchemaValidationError(
            f"Unexpected columns in {db_name}.{table_name}: got {cols}, expected {list(expected_cols)}"
        )


def validate_request_row(row: dict[str, str], filename: str) -> None:
    """Validate required fields, enums, ISO dates, and numeric types in request CSV rows."""
    cid = row.get("case_id", "").strip()
    if not cid or not row.get("campaign_id", "").strip():
        raise SchemaValidationError(f"{filename}: missing case_id or campaign_id in {row}")
    if not is_valid_iso_date(row.get("as_of")) or not is_valid_iso_date(row.get("decision_deadline")):
        raise SchemaValidationError(f"{filename}: invalid ISO date for {cid}")
    if row["decision_deadline"] < row["as_of"]:
        raise SchemaValidationError(f"{filename}: decision_deadline < as_of for {cid}")
    if row.get("objective") not in VALID_OBJECTIVES:
        raise SchemaValidationError(f"{filename}: invalid objective {row.get('objective')!r} for {cid}")
    if row.get("secondary_operator") not in VALID_OPERATORS:
        raise SchemaValidationError(
            f"{filename}: invalid secondary_operator {row.get('secondary_operator')!r} for {cid}"
        )
    budget = to_decimal(row.get("budget_usd"), field_name="budget_usd")
    if budget is None or budget < 0:
        raise SchemaValidationError(f"{filename}: invalid budget_usd for {cid}")
    limit_pct = to_decimal(row.get("secondary_limit_pct"), field_name="secondary_limit_pct")
    if limit_pct is None or limit_pct < 0:
        raise SchemaValidationError(f"{filename}: invalid secondary_limit_pct for {cid}")
    if row.get("outcome_value_usd", "").strip():
        val = to_decimal(row["outcome_value_usd"], field_name="outcome_value_usd")
        if val is None or val < 0:
            raise SchemaValidationError(f"{filename}: invalid outcome_value_usd for {cid}")
    if row.get("incentive_cost_usd", "").strip():
        inc = to_decimal(row["incentive_cost_usd"], field_name="incentive_cost_usd")
        if inc is None or inc < 0:
            raise SchemaValidationError(f"{filename}: invalid incentive_cost_usd for {cid}")


def validate_normalized_integrity(conn: sqlite3.Connection) -> None:
    """Validate cross-table foreign keys and numeric bounds inside normalized.sqlite."""
    orphan_dels = conn.execute(
        """
        SELECT COUNT(*) FROM deliveries d
        WHERE NOT EXISTS (SELECT 1 FROM case_scopes s WHERE s.scope_id = d.scope_id)
           OR NOT EXISTS (SELECT 1 FROM ads a WHERE a.ad_id = d.ad_id)
        """
    ).fetchone()[0]
    if orphan_dels:
        raise SchemaValidationError(f"Found {orphan_dels} orphan rows in deliveries")

    orphan_outcomes = conn.execute(
        """
        SELECT COUNT(*) FROM outcome_reports o
        WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = o.delivery_id)
        """
    ).fetchone()[0]
    if orphan_outcomes:
        raise SchemaValidationError(f"Found {orphan_outcomes} orphan rows in outcome_reports")

    orphan_sec = conn.execute(
        """
        SELECT COUNT(*) FROM secondary_reports s
        WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = s.delivery_id)
        """
    ).fetchone()[0]
    if orphan_sec:
        raise SchemaValidationError(f"Found {orphan_sec} orphan rows in secondary_reports")

    orphan_limits = conn.execute(
        """
        SELECT COUNT(*) FROM ad_limits l
        WHERE NOT EXISTS (SELECT 1 FROM case_scopes s WHERE s.scope_id = l.scope_id)
           OR NOT EXISTS (SELECT 1 FROM ads a WHERE a.ad_id = l.ad_id)
        """
    ).fetchone()[0]
    if orphan_limits:
        raise SchemaValidationError(f"Found {orphan_limits} orphan rows in ad_limits")

    orphan_ab = conn.execute(
        """
        SELECT COUNT(*) FROM ab_tests t
        WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = t.delivery_id)
        """
    ).fetchone()[0]
    if orphan_ab:
        raise SchemaValidationError(f"Found {orphan_ab} orphan rows in ab_tests")

    orphan_vsm = conn.execute(
        """
        SELECT COUNT(*) FROM video_segment_metrics v
        WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = v.delivery_id)
        """
    ).fetchone()[0]
    if orphan_vsm:
        raise SchemaValidationError(f"Found {orphan_vsm} orphan rows in video_segment_metrics")

    # Sanity bounds
    bad_dates = conn.execute(
        """
        SELECT COUNT(*) FROM outcome_reports WHERE settles_on IS NOT NULL AND settles_on < reported_on
        """
    ).fetchone()[0]
    if bad_dates:
        raise SchemaValidationError(f"Found {bad_dates} outcome_reports with settles_on < reported_on")

    # Validate Decimal fields parse cleanly
    for table, cols in (
        ("requests", ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct")),
        ("case_scopes", ("max_spend_usd",)),
        ("deliveries", ("spend_usd",)),
        ("ad_limits", ("max_spend_usd",)),
    ):
        for col in cols:
            for (val,) in conn.execute(f"SELECT {col} FROM {table} WHERE {col} IS NOT NULL"):
                to_decimal(val, field_name=f"{table}.{col}")
    for (val,) in conn.execute("SELECT remaining_capacity FROM ad_limits WHERE remaining_capacity IS NOT NULL"):
        cap = to_int(val, field_name="ad_limits.remaining_capacity")
        if cap is None or cap < 0:
            raise SchemaValidationError(f"Invalid remaining_capacity {val!r}")
