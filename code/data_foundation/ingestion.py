"""Incremental data ingestion and normalization into .data_cache/normalized.sqlite."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from .audit import append_audit_event, utc_now_iso
from .config import (
    AUDIT_LOG_PATH,
    CACHE_DIR,
    CSV_FILES,
    DATASET_DIR,
    MANIFEST_PATH,
    NORMALIZATION_VERSION,
    NORMALIZED_DB_PATH,
    SCHEMA_VERSION,
    SQLITE_FILES,
)
from .models import SyncDatasetReport
from .normalizer import (
    is_valid_iso_date,
    normalize_age_band,
    normalize_categorical,
    normalize_language_tag,
    normalize_matching_text,
    split_media_paths,
    to_decimal,
    to_int,
    validate_media_asset_path,
)
from .schema_validator import (
    SchemaValidationError,
    validate_csv_header,
    validate_normalized_integrity,
    validate_request_row,
    validate_sqlite_schema,
)

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = OFF;

CREATE TABLE IF NOT EXISTS requests (
    case_id TEXT PRIMARY KEY NOT NULL,
    dataset_split TEXT NOT NULL CHECK (dataset_split IN ('scored', 'sample')),
    campaign_id TEXT NOT NULL,
    raw_question TEXT NOT NULL,
    norm_question TEXT NOT NULL,
    as_of TEXT NOT NULL,
    decision_deadline TEXT NOT NULL,
    budget_usd TEXT NOT NULL,
    objective TEXT NOT NULL,
    success_event TEXT NOT NULL,
    outcome_value_usd TEXT,
    incentive_cost_usd TEXT,
    secondary_metric TEXT NOT NULL,
    secondary_operator TEXT NOT NULL,
    secondary_limit_pct TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_requests_campaign ON requests(campaign_id);

CREATE TABLE IF NOT EXISTS sample_outputs (
    case_id TEXT PRIMARY KEY NOT NULL,
    allocations_json TEXT NOT NULL,
    unallocated_budget_usd TEXT NOT NULL,
    decision_metrics_json TEXT NOT NULL,
    creative_recommendations_json TEXT NOT NULL,
    comparisons_json TEXT NOT NULL,
    evidence_refs_json TEXT NOT NULL,
    rationale TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campaign_briefs (
    campaign_id TEXT PRIMARY KEY NOT NULL,
    brief_file TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    about TEXT NOT NULL,
    primary_metric_text TEXT NOT NULL,
    qualifying_outcome_text TEXT NOT NULL,
    total_budget_text TEXT NOT NULL,
    total_budget_usd TEXT,
    testing_allowance_text TEXT NOT NULL,
    testing_allowance_usd TEXT,
    decision_deadline_text TEXT NOT NULL,
    raw_markdown TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ads (
    ad_id TEXT PRIMARY KEY NOT NULL,
    campaign_id TEXT NOT NULL,
    ad_source TEXT NOT NULL CHECK (ad_source IN ('campaign', 'peer')),
    raw_brand TEXT NOT NULL,
    norm_brand TEXT NOT NULL,
    raw_ad_copy TEXT,
    norm_ad_copy TEXT,
    has_ad_copy INTEGER NOT NULL,
    raw_cta TEXT,
    norm_cta TEXT,
    has_cta INTEGER NOT NULL,
    raw_media_path TEXT NOT NULL,
    media_status TEXT NOT NULL,
    is_carousel INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ads_campaign ON ads(campaign_id);

CREATE TABLE IF NOT EXISTS ad_media (
    ad_id TEXT NOT NULL,
    carousel_index INTEGER NOT NULL,
    raw_path TEXT NOT NULL,
    norm_path TEXT NOT NULL,
    media_type TEXT NOT NULL,
    path_safe INTEGER NOT NULL,
    exists_on_disk INTEGER NOT NULL,
    file_size_bytes INTEGER,
    error TEXT,
    PRIMARY KEY (ad_id, carousel_index)
);

CREATE TABLE IF NOT EXISTS case_scopes (
    scope_id TEXT PRIMARY KEY NOT NULL,
    case_id TEXT,
    country TEXT NOT NULL,
    raw_region TEXT,
    norm_region TEXT,
    raw_audience TEXT NOT NULL,
    norm_audience TEXT NOT NULL,
    platform TEXT NOT NULL,
    channel TEXT NOT NULL,
    device TEXT,
    os TEXT,
    raw_language TEXT,
    norm_language TEXT,
    raw_age_band TEXT,
    norm_age_band TEXT,
    eligible INTEGER,
    max_spend_usd TEXT
);
CREATE INDEX IF NOT EXISTS idx_scopes_case ON case_scopes(case_id);

CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id TEXT PRIMARY KEY NOT NULL,
    scope_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    delivery_date TEXT NOT NULL,
    impressions INTEGER NOT NULL,
    clicks INTEGER NOT NULL,
    interactions INTEGER,
    video_starts INTEGER,
    spend_usd TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_deliveries_scope ON deliveries(scope_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_ad ON deliveries(ad_id);

CREATE TABLE IF NOT EXISTS ad_limits (
    limit_id TEXT PRIMARY KEY NOT NULL,
    scope_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    max_spend_usd TEXT,
    remaining_capacity INTEGER,
    effective_on TEXT NOT NULL,
    reported_on TEXT NOT NULL,
    raw_reason TEXT NOT NULL,
    norm_reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_limits_scope_ad ON ad_limits(scope_id, ad_id);

CREATE TABLE IF NOT EXISTS outcome_reports (
    report_id TEXT PRIMARY KEY NOT NULL,
    delivery_id TEXT NOT NULL,
    event TEXT NOT NULL,
    stage TEXT NOT NULL,
    count INTEGER,
    reported_on TEXT NOT NULL,
    settles_on TEXT,
    raw_measurement_definition TEXT,
    norm_measurement_definition TEXT
);
CREATE INDEX IF NOT EXISTS idx_outcomes_del_ev ON outcome_reports(delivery_id, event);

CREATE TABLE IF NOT EXISTS secondary_reports (
    report_id TEXT PRIMARY KEY NOT NULL,
    delivery_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    numerator INTEGER,
    denominator INTEGER,
    window_days INTEGER NOT NULL,
    reported_on TEXT NOT NULL,
    settles_on TEXT
);
CREATE INDEX IF NOT EXISTS idx_sec_del_metric ON secondary_reports(delivery_id, metric);

CREATE TABLE IF NOT EXISTS ab_tests (
    comparison_id TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    delivery_id TEXT NOT NULL,
    raw_assignment_method TEXT NOT NULL,
    norm_assignment_method TEXT NOT NULL,
    raw_changed_element TEXT NOT NULL,
    norm_changed_element TEXT NOT NULL,
    raw_held_fixed TEXT NOT NULL,
    norm_held_fixed TEXT NOT NULL,
    reported_on TEXT NOT NULL,
    PRIMARY KEY (comparison_id, arm_id, delivery_id)
);
CREATE INDEX IF NOT EXISTS idx_ab_delivery ON ab_tests(delivery_id);

CREATE TABLE IF NOT EXISTS video_segment_metrics (
    segment_report_id TEXT PRIMARY KEY NOT NULL,
    delivery_id TEXT NOT NULL,
    segment_start_ms INTEGER NOT NULL,
    segment_end_ms INTEGER NOT NULL,
    playbacks_at_start INTEGER NOT NULL,
    playbacks_at_end INTEGER NOT NULL,
    cta_clicks INTEGER,
    reported_on TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vsm_delivery ON video_segment_metrics(delivery_id);

CREATE TABLE IF NOT EXISTS media_files (
    rel_path TEXT PRIMARY KEY NOT NULL,
    media_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _collect_source_fingerprints(
    dataset_dir: Path,
    previous_files: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Collect fingerprints for all relevant files under dataset/.

    Uses size_bytes + mtime_ns as a fast stat precheck when hashing large media/SQLite files,
    re-hashing whenever size or mtime changes (or when force/new).
    """
    candidates: list[Path] = []
    for name in CSV_FILES:
        p = dataset_dir / name
        if p.is_file():
            candidates.append(p)
    for name in SQLITE_FILES:
        p = dataset_dir / name
        if p.is_file():
            candidates.append(p)
    briefs_dir = dataset_dir / "campaign_briefs"
    if briefs_dir.is_dir():
        candidates.extend(sorted(p for p in briefs_dir.glob("*.md") if p.is_file()))
    media_dir = dataset_dir / "media"
    if media_dir.is_dir():
        candidates.extend(sorted(p for p in media_dir.rglob("*") if p.is_file()))

    fingerprints: dict[str, dict[str, Any]] = {}
    for p in candidates:
        rel = p.relative_to(dataset_dir).as_posix()
        st = p.stat()
        prev = previous_files.get(rel)
        if prev and prev.get("size_bytes") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns:
            digest = prev["sha256"]
        else:
            digest = _sha256_file(p)
        fingerprints[rel] = {
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": digest,
        }
    return fingerprints


def _parse_brief_markdown(path: Path) -> dict[str, Any]:
    raw_md = path.read_text(encoding="utf-8")
    lines = raw_md.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else path.stem
    cid_match = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", raw_md)
    if not cid_match:
        raise SchemaValidationError(f"Missing Campaign ID in brief {path.name}")
    campaign_id = cid_match.group(1).strip()

    about_match = re.search(
        r"## What the campaign is about\s+(.*?)\s+## Success criteria",
        raw_md,
        re.DOTALL,
    )
    about = about_match.group(1).strip() if about_match else ""

    def _bullet(label: str) -> str:
        m = re.search(rf"-\s*\*\*{re.escape(label)}\*\*\s*(.+)", raw_md)
        return m.group(1).strip() if m else ""

    primary_text = _bullet("Primary metric")
    qualifying_text = _bullet("Qualifying outcome")
    total_budget_text = _bullet("Total budget")
    testing_text = _bullet("Testing allowance")
    deadline_text = _bullet("Decision deadline")

    def _usd_from_text(txt: str) -> str | None:
        m = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", txt, re.I)
        return str(to_decimal(m.group(1), field_name="brief_usd")) if m else None

    return {
        "campaign_id": campaign_id,
        "brief_file": path.name,
        "title": title,
        "about": about,
        "primary_metric_text": primary_text,
        "qualifying_outcome_text": qualifying_text,
        "total_budget_text": total_budget_text,
        "total_budget_usd": _usd_from_text(total_budget_text),
        "testing_allowance_text": testing_text,
        "testing_allowance_usd": _usd_from_text(testing_text),
        "decision_deadline_text": deadline_text,
        "raw_markdown": raw_md,
    }


def _ingest_requests_csv(
    norm_conn: sqlite3.Connection,
    csv_path: Path,
    filename: str,
    dataset_split: str,
) -> None:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        validate_csv_header(filename, reader.fieldnames)
        rows = list(reader)

    norm_conn.execute("DELETE FROM requests WHERE dataset_split = ?", (dataset_split,))
    records = []
    for row in rows:
        validate_request_row(row, filename)
        budget = to_decimal(row["budget_usd"], field_name="budget_usd")
        outcome_val = to_decimal(row["outcome_value_usd"], field_name="outcome_value_usd")
        incentive = to_decimal(row["incentive_cost_usd"], field_name="incentive_cost_usd")
        limit_pct = to_decimal(row["secondary_limit_pct"], field_name="secondary_limit_pct")
        records.append(
            (
                row["case_id"].strip(),
                dataset_split,
                row["campaign_id"].strip(),
                row["question"],
                normalize_matching_text(row["question"]) or "",
                row["as_of"].strip(),
                row["decision_deadline"].strip(),
                str(budget),
                row["objective"].strip(),
                row["success_event"].strip(),
                str(outcome_val) if outcome_val is not None else None,
                str(incentive) if incentive is not None else None,
                row["secondary_metric"].strip(),
                row["secondary_operator"].strip(),
                str(limit_pct),
            )
        )
    norm_conn.executemany(
        """
        INSERT INTO requests (
            case_id, dataset_split, campaign_id, raw_question, norm_question,
            as_of, decision_deadline, budget_usd, objective, success_event,
            outcome_value_usd, incentive_cost_usd, secondary_metric,
            secondary_operator, secondary_limit_pct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        records,
    )


def _ingest_sample_output_csv(norm_conn: sqlite3.Connection, csv_path: Path) -> None:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        validate_csv_header("sample_output.csv", reader.fieldnames)
        rows = list(reader)
    norm_conn.execute("DELETE FROM sample_outputs")
    norm_conn.executemany(
        """
        INSERT INTO sample_outputs (
            case_id, allocations_json, unallocated_budget_usd,
            decision_metrics_json, creative_recommendations_json,
            comparisons_json, evidence_refs_json, rationale
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["case_id"].strip(),
                r["allocations_json"],
                r["unallocated_budget_usd"],
                r["decision_metrics_json"],
                r["creative_recommendations_json"],
                r["comparisons_json"],
                r["evidence_refs_json"],
                r["rationale"],
            )
            for r in rows
        ],
    )


def _read_source_rows(db_path: Path, table_name: str) -> list[sqlite3.Row]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
    finally:
        conn.close()


def _ingest_ads_and_media(
    norm_conn: sqlite3.Connection,
    dataset_dir: Path,
    *,
    reload_ads: bool,
    reload_media_index: bool,
    fingerprints: dict[str, dict[str, Any]],
) -> None:
    media_dir = dataset_dir / "media"
    if reload_media_index:
        norm_conn.execute("DELETE FROM media_files")
        media_rows = []
        for rel, meta in sorted(fingerprints.items()):
            if rel.startswith("media/"):
                val = validate_media_asset_path(rel, dataset_dir=dataset_dir, media_dir=media_dir)
                media_rows.append((rel, val["media_type"], meta["size_bytes"], meta["sha256"]))
        norm_conn.executemany(
            "INSERT INTO media_files (rel_path, media_type, file_size_bytes, sha256) VALUES (?, ?, ?, ?)",
            media_rows,
        )

    if reload_ads:
        db_path = dataset_dir / "ads.sqlite"
        validate_sqlite_schema("ads.sqlite", db_path)
        rows = _read_source_rows(db_path, "ads")
        norm_conn.execute("DELETE FROM ads")
        norm_conn.execute("DELETE FROM ad_media")
        ad_records = []
        media_records = []
        for r in rows:
            raw_copy = r["ad_copy"]
            norm_copy = normalize_matching_text(raw_copy)
            has_copy = 1 if (raw_copy is not None and raw_copy.strip() != "") else 0

            raw_cta = r["cta"]
            norm_cta = normalize_matching_text(raw_cta)
            has_cta = 1 if (raw_cta is not None and raw_cta.strip() != "") else 0

            raw_media = r["media_path"] or ""
            split_paths = split_media_paths(raw_media)
            validated_assets = [
                validate_media_asset_path(p, dataset_dir=dataset_dir, media_dir=media_dir)
                for p in split_paths
            ]
            if not split_paths:
                media_status = "empty_text_only"
            elif all(a["path_safe"] and a["exists"] for a in validated_assets):
                media_status = "present"
            else:
                media_status = "missing_or_invalid"

            ad_records.append(
                (
                    r["ad_id"],
                    r["campaign_id"],
                    r["ad_source"],
                    r["brand"],
                    normalize_matching_text(r["brand"]) or r["brand"],
                    raw_copy,
                    norm_copy,
                    has_copy,
                    raw_cta,
                    norm_cta,
                    has_cta,
                    raw_media,
                    media_status,
                    1 if len(split_paths) > 1 else 0,
                )
            )
            for idx, asset in enumerate(validated_assets):
                media_records.append(
                    (
                        r["ad_id"],
                        idx,
                        asset["raw_path"],
                        asset["norm_path"],
                        asset["media_type"],
                        1 if asset["path_safe"] else 0,
                        1 if asset["exists"] else 0,
                        asset["file_size_bytes"],
                        asset["error"],
                    )
                )
        norm_conn.executemany(
            """
            INSERT INTO ads (
                ad_id, campaign_id, ad_source, raw_brand, norm_brand,
                raw_ad_copy, norm_ad_copy, has_ad_copy, raw_cta, norm_cta, has_cta,
                raw_media_path, media_status, is_carousel
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ad_records,
        )
        norm_conn.executemany(
            """
            INSERT INTO ad_media (
                ad_id, carousel_index, raw_path, norm_path, media_type,
                path_safe, exists_on_disk, file_size_bytes, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            media_records,
        )
    elif reload_media_index:
        # Re-validate existing ad_media rows against current media/ files on disk
        existing = norm_conn.execute(
            "SELECT ad_id, carousel_index, raw_path FROM ad_media ORDER BY ad_id, carousel_index"
        ).fetchall()
        updates = []
        per_ad_status: dict[str, list[bool]] = {}
        for ad_id, idx, raw_p in existing:
            asset = validate_media_asset_path(raw_p, dataset_dir=dataset_dir, media_dir=media_dir)
            ok = bool(asset["path_safe"] and asset["exists"])
            per_ad_status.setdefault(ad_id, []).append(ok)
            updates.append(
                (
                    asset["norm_path"],
                    asset["media_type"],
                    1 if asset["path_safe"] else 0,
                    1 if asset["exists"] else 0,
                    asset["file_size_bytes"],
                    asset["error"],
                    ad_id,
                    idx,
                )
            )
        norm_conn.executemany(
            """
            UPDATE ad_media
            SET norm_path=?, media_type=?, path_safe=?, exists_on_disk=?, file_size_bytes=?, error=?
            WHERE ad_id=? AND carousel_index=?
            """,
            updates,
        )
        for ad_id, flags in per_ad_status.items():
            status = "present" if all(flags) else "missing_or_invalid"
            norm_conn.execute("UPDATE ads SET media_status=? WHERE ad_id=?", (status, ad_id))


def _ingest_sqlite_table(norm_conn: sqlite3.Connection, dataset_dir: Path, db_name: str) -> None:
    db_path = dataset_dir / db_name
    validate_sqlite_schema(db_name, db_path)

    if db_name == "case_scopes.sqlite":
        rows = _read_source_rows(db_path, "case_scopes")
        norm_conn.execute("DELETE FROM case_scopes")
        norm_conn.executemany(
            """
            INSERT INTO case_scopes (
                scope_id, case_id, country, raw_region, norm_region,
                raw_audience, norm_audience, platform, channel, device, os,
                raw_language, norm_language, raw_age_band, norm_age_band,
                eligible, max_spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["scope_id"],
                    r["case_id"],
                    r["country"],
                    r["region"],
                    normalize_categorical(r["region"]),
                    r["audience"],
                    normalize_matching_text(r["audience"]) or r["audience"],
                    normalize_categorical(r["platform"]) or r["platform"],
                    normalize_categorical(r["channel"]) or r["channel"],
                    normalize_categorical(r["device"]),
                    normalize_categorical(r["os"]),
                    r["language"],
                    normalize_language_tag(r["language"]),
                    r["age_band"],
                    normalize_age_band(r["age_band"]),
                    r["eligible"],
                    str(to_decimal(r["max_spend_usd"], field_name="case_scopes.max_spend_usd"))
                    if r["max_spend_usd"] is not None
                    else None,
                )
                for r in rows
            ],
        )
    elif db_name == "delivery_report.sqlite":
        rows = _read_source_rows(db_path, "delivery_report")
        norm_conn.execute("DELETE FROM deliveries")
        records = []
        for r in rows:
            if not is_valid_iso_date(r["delivery_date"]):
                raise SchemaValidationError(f"Invalid delivery_date for {r['delivery_id']}")
            records.append(
                (
                    r["delivery_id"],
                    r["scope_id"],
                    r["ad_id"],
                    r["delivery_date"],
                    r["impressions"],
                    r["clicks"],
                    r["interactions"],
                    r["video_starts"],
                    str(to_decimal(r["spend_usd"], field_name="delivery_report.spend_usd")),
                )
            )
        norm_conn.executemany(
            """
            INSERT INTO deliveries (
                delivery_id, scope_id, ad_id, delivery_date,
                impressions, clicks, interactions, video_starts, spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
    elif db_name == "ad_limits.sqlite":
        rows = _read_source_rows(db_path, "ad_limits")
        norm_conn.execute("DELETE FROM ad_limits")
        records = []
        for r in rows:
            if not is_valid_iso_date(r["effective_on"]) or not is_valid_iso_date(r["reported_on"]):
                raise SchemaValidationError(f"Invalid date in ad_limits for {r['limit_id']}")
            records.append(
                (
                    r["limit_id"],
                    r["scope_id"],
                    r["ad_id"],
                    str(to_decimal(r["max_spend_usd"], field_name="ad_limits.max_spend_usd"))
                    if r["max_spend_usd"] is not None
                    else None,
                    r["remaining_capacity"],
                    r["effective_on"],
                    r["reported_on"],
                    r["reason"],
                    normalize_matching_text(r["reason"]) or r["reason"],
                )
            )
        norm_conn.executemany(
            """
            INSERT INTO ad_limits (
                limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                effective_on, reported_on, raw_reason, norm_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
    elif db_name == "outcome_reports.sqlite":
        rows = _read_source_rows(db_path, "outcome_reports")
        norm_conn.execute("DELETE FROM outcome_reports")
        records = []
        for r in rows:
            if not is_valid_iso_date(r["reported_on"]) or (
                r["settles_on"] is not None and not is_valid_iso_date(r["settles_on"])
            ):
                raise SchemaValidationError(f"Invalid date in outcome_reports for {r['report_id']}")
            records.append(
                (
                    r["report_id"],
                    r["delivery_id"],
                    r["event"],
                    r["stage"],
                    r["count"],
                    r["reported_on"],
                    r["settles_on"],
                    r["measurement_definition"],
                    normalize_matching_text(r["measurement_definition"]),
                )
            )
        norm_conn.executemany(
            """
            INSERT INTO outcome_reports (
                report_id, delivery_id, event, stage, count,
                reported_on, settles_on, raw_measurement_definition, norm_measurement_definition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
    elif db_name == "secondary_reports.sqlite":
        rows = _read_source_rows(db_path, "secondary_reports")
        norm_conn.execute("DELETE FROM secondary_reports")
        records = []
        for r in rows:
            if not is_valid_iso_date(r["reported_on"]) or (
                r["settles_on"] is not None and not is_valid_iso_date(r["settles_on"])
            ):
                raise SchemaValidationError(f"Invalid date in secondary_reports for {r['report_id']}")
            records.append(
                (
                    r["report_id"],
                    r["delivery_id"],
                    r["metric"],
                    r["numerator"],
                    r["denominator"],
                    r["window_days"],
                    r["reported_on"],
                    r["settles_on"],
                )
            )
        norm_conn.executemany(
            """
            INSERT INTO secondary_reports (
                report_id, delivery_id, metric, numerator, denominator,
                window_days, reported_on, settles_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
    elif db_name == "ab_tests.sqlite":
        rows = _read_source_rows(db_path, "ab_tests")
        norm_conn.execute("DELETE FROM ab_tests")
        records = []
        for r in rows:
            if not is_valid_iso_date(r["reported_on"]):
                raise SchemaValidationError(f"Invalid date in ab_tests for {r['comparison_id']}")
            records.append(
                (
                    r["comparison_id"],
                    r["arm_id"],
                    r["delivery_id"],
                    r["assignment_method"],
                    normalize_matching_text(r["assignment_method"]) or r["assignment_method"],
                    r["changed_element"],
                    normalize_matching_text(r["changed_element"]) or r["changed_element"],
                    r["held_fixed"],
                    normalize_matching_text(r["held_fixed"]) or r["held_fixed"],
                    r["reported_on"],
                )
            )
        norm_conn.executemany(
            """
            INSERT INTO ab_tests (
                comparison_id, arm_id, delivery_id,
                raw_assignment_method, norm_assignment_method,
                raw_changed_element, norm_changed_element,
                raw_held_fixed, norm_held_fixed, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
    elif db_name == "video_segment_metrics.sqlite":
        rows = _read_source_rows(db_path, "video_segment_metrics")
        norm_conn.execute("DELETE FROM video_segment_metrics")
        records = []
        for r in rows:
            if not is_valid_iso_date(r["reported_on"]):
                raise SchemaValidationError(f"Invalid date in video_segment_metrics for {r['segment_report_id']}")
            records.append(
                (
                    r["segment_report_id"],
                    r["delivery_id"],
                    r["segment_start_ms"],
                    r["segment_end_ms"],
                    r["playbacks_at_start"],
                    r["playbacks_at_end"],
                    r["cta_clicks"],
                    r["reported_on"],
                )
            )
        norm_conn.executemany(
            """
            INSERT INTO video_segment_metrics (
                segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )


def _media_summary(norm_conn: sqlite3.Connection) -> dict[str, int]:
    total_assets = norm_conn.execute("SELECT COUNT(*) FROM ad_media").fetchone()[0]
    valid_assets = norm_conn.execute(
        "SELECT COUNT(*) FROM ad_media WHERE path_safe = 1 AND exists_on_disk = 1"
    ).fetchone()[0]
    unsafe_assets = norm_conn.execute("SELECT COUNT(*) FROM ad_media WHERE path_safe = 0").fetchone()[0]
    missing_assets = norm_conn.execute("SELECT COUNT(*) FROM ad_media WHERE exists_on_disk = 0").fetchone()[0]
    carousel_ads = norm_conn.execute("SELECT COUNT(*) FROM ads WHERE is_carousel = 1").fetchone()[0]
    text_only_ads = norm_conn.execute(
        "SELECT COUNT(*) FROM ads WHERE media_status = 'empty_text_only'"
    ).fetchone()[0]
    return {
        "total_ad_media_assets": total_assets,
        "valid_assets": valid_assets,
        "unsafe_assets": unsafe_assets,
        "missing_assets": missing_assets,
        "carousel_ads": carousel_ads,
        "text_only_ads": text_only_ads,
    }


def sync_dataset(
    *,
    dataset_dir: Path = DATASET_DIR,
    cache_dir: Path = CACHE_DIR,
    force_rebuild: bool = False,
) -> SyncDatasetReport:
    """Incrementally ingest, validate, and normalize dataset/ into cache_dir/normalized.sqlite.

    Skips unchanged sources based on file SHA-256 + schema/normalization versions.
    Never modifies anything inside dataset_dir.
    """
    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = cache_dir / NORMALIZED_DB_PATH.name
    manifest_path = cache_dir / MANIFEST_PATH.name
    audit_path = cache_dir / AUDIT_LOG_PATH.name

    prev_manifest: dict[str, Any] = {}
    if not force_rebuild and manifest_path.is_file() and db_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_manifest = {}

    prev_files: dict[str, dict[str, Any]] = prev_manifest.get("files", {})
    version_match = (
        prev_manifest.get("schema_version") == SCHEMA_VERSION
        and prev_manifest.get("normalization_version") == NORMALIZATION_VERSION
    )
    current_files = _collect_source_fingerprints(dataset_dir, prev_files if version_match else {})

    is_full_build = force_rebuild or not db_path.is_file() or not prev_manifest or not version_match
    if is_full_build:
        changed = sorted(current_files.keys())
        removed: list[str] = []
        skipped: list[str] = []
    else:
        changed = sorted(
            rel
            for rel, meta in current_files.items()
            if rel not in prev_files or prev_files[rel]["sha256"] != meta["sha256"]
        )
        removed = sorted(rel for rel in prev_files if rel not in current_files)
        skipped = sorted(rel for rel in current_files if rel not in changed)

    if not is_full_build and not changed and not removed:
        norm_conn = sqlite3.connect(db_path)
        try:
            summary = _media_summary(norm_conn)
        finally:
            norm_conn.close()
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        report = SyncDatasetReport(
            status="skipped_unchanged",
            cache_dir=str(cache_dir),
            normalized_db_path=str(db_path),
            manifest_path=str(manifest_path),
            checked_files=len(current_files),
            reprocessed_sources=[],
            skipped_sources=skipped,
            removed_sources=[],
            schema_validation_passed=True,
            media_validation_summary=summary,
            duration_ms=dur_ms,
            timestamp=utc_now_iso(),
        )
        append_audit_event(
            event_type="data_sync",
            status="skipped_unchanged",
            details={"checked_files": len(current_files), "duration_ms": dur_ms},
            audit_path=audit_path,
        )
        return report

    tmp_db = db_path if not is_full_build else cache_dir / f".{db_path.name}.tmp"
    if is_full_build and tmp_db.exists():
        tmp_db.unlink()

    norm_conn = sqlite3.connect(tmp_db)
    try:
        norm_conn.executescript(_DDL)

        changed_set = set(changed)
        removed_set = set(removed)

        # CSV files
        if "marketing_requests.csv" in changed_set:
            _ingest_requests_csv(
                norm_conn, dataset_dir / "marketing_requests.csv", "marketing_requests.csv", "scored"
            )
        if "sample_marketing_requests.csv" in changed_set:
            _ingest_requests_csv(
                norm_conn,
                dataset_dir / "sample_marketing_requests.csv",
                "sample_marketing_requests.csv",
                "sample",
            )
        if "sample_output.csv" in changed_set:
            _ingest_sample_output_csv(norm_conn, dataset_dir / "sample_output.csv")

        # Campaign briefs (incremental per brief file)
        changed_briefs = [r for r in changed if r.startswith("campaign_briefs/")]
        removed_briefs = [r for r in removed if r.startswith("campaign_briefs/")]
        for rel in removed_briefs:
            norm_conn.execute("DELETE FROM campaign_briefs WHERE brief_file = ?", (Path(rel).name,))
        for rel in changed_briefs:
            parsed = _parse_brief_markdown(dataset_dir / rel)
            norm_conn.execute(
                """
                INSERT INTO campaign_briefs (
                    campaign_id, brief_file, title, about, primary_metric_text,
                    qualifying_outcome_text, total_budget_text, total_budget_usd,
                    testing_allowance_text, testing_allowance_usd,
                    decision_deadline_text, raw_markdown
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(campaign_id) DO UPDATE SET
                    brief_file=excluded.brief_file,
                    title=excluded.title,
                    about=excluded.about,
                    primary_metric_text=excluded.primary_metric_text,
                    qualifying_outcome_text=excluded.qualifying_outcome_text,
                    total_budget_text=excluded.total_budget_text,
                    total_budget_usd=excluded.total_budget_usd,
                    testing_allowance_text=excluded.testing_allowance_text,
                    testing_allowance_usd=excluded.testing_allowance_usd,
                    decision_deadline_text=excluded.decision_deadline_text,
                    raw_markdown=excluded.raw_markdown
                """,
                (
                    parsed["campaign_id"],
                    parsed["brief_file"],
                    parsed["title"],
                    parsed["about"],
                    parsed["primary_metric_text"],
                    parsed["qualifying_outcome_text"],
                    parsed["total_budget_text"],
                    parsed["total_budget_usd"],
                    parsed["testing_allowance_text"],
                    parsed["testing_allowance_usd"],
                    parsed["decision_deadline_text"],
                    parsed["raw_markdown"],
                ),
            )

        # Ads + Media
        media_changed = any(r.startswith("media/") for r in changed_set | removed_set)
        ads_changed = "ads.sqlite" in changed_set
        if ads_changed or media_changed:
            _ingest_ads_and_media(
                norm_conn,
                dataset_dir,
                reload_ads=ads_changed,
                reload_media_index=media_changed or is_full_build,
                fingerprints=current_files,
            )

        # Remaining SQLite databases
        for db_name in SQLITE_FILES:
            if db_name != "ads.sqlite" and db_name in changed_set:
                _ingest_sqlite_table(norm_conn, dataset_dir, db_name)

        validate_normalized_integrity(norm_conn)
        summary = _media_summary(norm_conn)
        norm_conn.commit()
    finally:
        norm_conn.close()

    if is_full_build and tmp_db != db_path:
        os.replace(tmp_db, db_path)

    new_manifest = {
        "schema_version": SCHEMA_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "updated_at": utc_now_iso(),
        "files": current_files,
    }
    tmp_manifest = cache_dir / f".{manifest_path.name}.tmp"
    tmp_manifest.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    status = "full_build" if is_full_build else "incremental_update"
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report = SyncDatasetReport(
        status=status,
        cache_dir=str(cache_dir),
        normalized_db_path=str(db_path),
        manifest_path=str(manifest_path),
        checked_files=len(current_files),
        reprocessed_sources=changed,
        skipped_sources=skipped,
        removed_sources=removed,
        schema_validation_passed=True,
        media_validation_summary=summary,
        duration_ms=dur_ms,
        timestamp=utc_now_iso(),
    )
    append_audit_event(
        event_type="data_sync",
        status=status,
        details={
            "checked_files": len(current_files),
            "reprocessed_count": len(changed),
            "skipped_count": len(skipped),
            "removed_count": len(removed),
            "media_validation_summary": summary,
            "duration_ms": dur_ms,
        },
        audit_path=audit_path,
    )
    return report
