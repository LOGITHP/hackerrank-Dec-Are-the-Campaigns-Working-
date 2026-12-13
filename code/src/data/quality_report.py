"""Dataset-wide DataQualityReport across all 18 anomaly and normalization rules."""

from __future__ import annotations

import re
import sqlite3
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, Field

from data_foundation.audit import utc_now_iso
from data_foundation.ingestion import sync_dataset
from data_foundation.normalizer import is_valid_iso_date, to_decimal
from src.config import get_settings

_ID_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("requests", "case_id", re.compile(r"^case_\d+$")),
    ("case_scopes", "scope_id", re.compile(r"^scope_\d+$")),
    ("ads", "ad_id", re.compile(r"^ad_\d+$")),
    ("deliveries", "delivery_id", re.compile(r"^delivery_\d+$")),
    ("outcome_reports", "report_id", re.compile(r"^outcome-report_\d+$")),
    ("secondary_reports", "report_id", re.compile(r"^secondary-report_\d+$")),
    ("ad_limits", "limit_id", re.compile(r"^ad-limit_\d+$")),
    ("ab_tests", "comparison_id", re.compile(r"^ab-test_\d+$")),
    ("ab_tests", "arm_id", re.compile(r"^arm_\d+$")),
    ("video_segment_metrics", "segment_report_id", re.compile(r"^video-segment_\d+$")),
)

_PARTIAL_EVENTS = ("landing_page_session", "landing_engaged_session")
_PLACEHOLDER_EVENTS = ("dashboard_display_count", "planning_deck_credited_outcomes")


class QualityRuleSummary(BaseModel):
    """Structured count, sub-metrics, and sample source IDs for one quality rule."""

    rule_id: int
    rule_key: str
    title: str
    count: int
    subcounts: dict[str, int] = Field(default_factory=dict)
    sample_ids: list[str] = Field(default_factory=list)


class DataQualityReport(BaseModel):
    """Comprehensive 18-rule data quality audit over normalized.sqlite."""

    cache_dir: str
    db_path: str
    generated_at: str
    dataset_totals: dict[str, int] = Field(default_factory=dict)

    duplicate_outcome_snapshot_groups: int
    duplicate_outcome_extra_rows: int
    duplicate_secondary_snapshot_groups: int
    duplicate_secondary_extra_rows: int
    future_outcomes_count: int
    future_secondary_reports_count: int
    future_effective_ad_limits_count: int
    future_reported_ad_limits_count: int
    placeholder_metrics_count: int
    incomplete_final_day_metrics_count: int
    peer_only_ads_count: int
    peer_only_deliveries_count: int
    peer_only_outcome_reports_count: int
    peer_only_secondary_reports_count: int
    null_scope_capacities_count: int
    zero_scope_capacities_count: int
    scope_collisions_count: int
    multi_delivery_scope_ad_pairs_count: int
    multi_delivery_ab_arms_count: int
    missing_media_paths_count: int
    text_only_ads_count: int
    carousel_ads_count: int
    null_ad_copy_count: int
    null_cta_count: int
    missing_language_tags_count: int
    invalid_or_orphan_ids_count: int
    normalization_adjustments_count: int

    rules: dict[str, QualityRuleSummary] = Field(default_factory=dict)

    def to_markdown(self) -> str:
        """Render a concise human-readable Markdown summary of all 18 rules."""
        lines = [
            "## Data Quality Report",
            "",
            f"- **Database:** `{self.db_path}`",
            f"- **Generated:** `{self.generated_at}`",
            f"- **Totals:** {self.dataset_totals}",
            "",
            "| # | Rule | Key | Count | Details |",
            "| --- | --- | --- | ---: | --- |",
        ]
        for rule in sorted(self.rules.values(), key=lambda r: r.rule_id):
            details = ", ".join(f"{k}={v}" for k, v in rule.subcounts.items()) or "-"
            lines.append(
                f"| {rule.rule_id} | {rule.title} | `{rule.rule_key}` | {rule.count} | {details} |"
            )
        return "\n".join(lines) + "\n"


def _add_rule(
    rules: dict[str, QualityRuleSummary],
    *,
    rule_id: int,
    rule_key: str,
    title: str,
    count: int,
    subcounts: dict[str, int] | None = None,
    sample_ids: list[str] | None = None,
) -> None:
    rules[rule_key] = QualityRuleSummary(
        rule_id=rule_id,
        rule_key=rule_key,
        title=title,
        count=count,
        subcounts=subcounts or {},
        sample_ids=(sample_ids or [])[:25],
    )


def _count_invalid_ids_and_orphans(conn: sqlite3.Connection) -> tuple[int, dict[str, int], list[str]]:
    orphan_queries = {
        "orphan_deliveries": """
            SELECT delivery_id FROM deliveries d
            WHERE NOT EXISTS (SELECT 1 FROM case_scopes s WHERE s.scope_id = d.scope_id)
               OR NOT EXISTS (SELECT 1 FROM ads a WHERE a.ad_id = d.ad_id)
        """,
        "orphan_outcomes": """
            SELECT report_id FROM outcome_reports o
            WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = o.delivery_id)
        """,
        "orphan_secondary": """
            SELECT report_id FROM secondary_reports s
            WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = s.delivery_id)
        """,
        "orphan_ad_limits": """
            SELECT limit_id FROM ad_limits l
            WHERE NOT EXISTS (SELECT 1 FROM case_scopes s WHERE s.scope_id = l.scope_id)
               OR NOT EXISTS (SELECT 1 FROM ads a WHERE a.ad_id = l.ad_id)
        """,
        "orphan_ab_tests": """
            SELECT comparison_id || ':' || arm_id FROM ab_tests t
            WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = t.delivery_id)
        """,
        "orphan_video_segments": """
            SELECT segment_report_id FROM video_segment_metrics v
            WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.delivery_id = v.delivery_id)
        """,
        "orphan_ad_media": """
            SELECT ad_id || ':' || carousel_index FROM ad_media m
            WHERE NOT EXISTS (SELECT 1 FROM ads a WHERE a.ad_id = m.ad_id)
        """,
    }
    subcounts: dict[str, int] = {}
    samples: list[str] = []
    total = 0

    for label, sql in orphan_queries.items():
        rows = [r[0] for r in conn.execute(sql).fetchall()]
        subcounts[label] = len(rows)
        total += len(rows)
        samples.extend(rows[:5])

    bad_format = 0
    for table, col, pattern in _ID_PATTERNS:
        vals = [r[0] for r in conn.execute(f'SELECT DISTINCT "{col}" FROM "{table}"').fetchall()]
        invalid = [v for v in vals if not v or not pattern.match(v)]
        bad_format += len(invalid)
        samples.extend(invalid[:5])
    subcounts["invalid_id_format"] = bad_format
    total += bad_format
    return total, subcounts, samples


def _count_invalid_dates(conn: sqlite3.Connection) -> int:
    date_checks = (
        ("requests", ("as_of", "decision_deadline")),
        ("deliveries", ("delivery_date",)),
        ("ad_limits", ("effective_on", "reported_on")),
        ("outcome_reports", ("reported_on",)),
        ("secondary_reports", ("reported_on",)),
        ("ab_tests", ("reported_on",)),
        ("video_segment_metrics", ("reported_on",)),
    )
    bad = 0
    for table, cols in date_checks:
        for col in cols:
            for (val,) in conn.execute(f'SELECT "{col}" FROM "{table}"').fetchall():
                if not is_valid_iso_date(val):
                    bad += 1
    return bad


def build_data_quality_report(
    cache_dir: Path | None = None,
    *,
    dataset_dir: Path | None = None,
    auto_sync: bool = True,
) -> DataQualityReport:
    """Compute a deterministic 18-rule DataQualityReport over normalized.sqlite."""
    settings = get_settings()
    resolved_cache = cache_dir or settings.cache_dir
    resolved_dataset = dataset_dir or settings.dataset_dir
    db_path = resolved_cache / "normalized.sqlite"

    if auto_sync and not db_path.is_file():
        sync_dataset(dataset_dir=resolved_dataset, cache_dir=resolved_cache)

    if not db_path.is_file():
        raise FileNotFoundError(f"Normalized SQLite database not found: {db_path}")

    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        totals = {
            t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            for t in (
                "requests",
                "campaign_briefs",
                "case_scopes",
                "ads",
                "ad_media",
                "deliveries",
                "outcome_reports",
                "secondary_reports",
                "ad_limits",
                "ab_tests",
                "video_segment_metrics",
                "media_files",
            )
        }

        rules: dict[str, QualityRuleSummary] = {}

        # 1. Duplicate report snapshots
        dup_out_rows = conn.execute(
            """
            SELECT delivery_id || ':' || event AS grp, COUNT(*) AS cnt
            FROM outcome_reports
            GROUP BY delivery_id, event
            HAVING COUNT(*) > 1
            ORDER BY delivery_id, event
            """
        ).fetchall()
        dup_sec_rows = conn.execute(
            """
            SELECT delivery_id || ':' || metric AS grp, COUNT(*) AS cnt
            FROM secondary_reports
            GROUP BY delivery_id, metric
            HAVING COUNT(*) > 1
            ORDER BY delivery_id, metric
            """
        ).fetchall()
        dup_out_groups = len(dup_out_rows)
        dup_out_extra = sum(r["cnt"] - 1 for r in dup_out_rows)
        dup_sec_groups = len(dup_sec_rows)
        dup_sec_extra = sum(r["cnt"] - 1 for r in dup_sec_rows)
        _add_rule(
            rules,
            rule_id=1,
            rule_key="duplicate_report_snapshots",
            title="Duplicate report snapshots",
            count=dup_out_groups + dup_sec_groups,
            subcounts={
                "outcome_groups": dup_out_groups,
                "outcome_extra_rows": dup_out_extra,
                "secondary_groups": dup_sec_groups,
                "secondary_extra_rows": dup_sec_extra,
            },
            sample_ids=[r["grp"] for r in dup_out_rows[:12]] + [r["grp"] for r in dup_sec_rows[:12]],
        )

        # 2. Future outcomes (reported_on > as_of)
        fut_out_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT DISTINCT o.report_id
                FROM outcome_reports o
                JOIN deliveries d ON d.delivery_id = o.delivery_id
                JOIN case_scopes s ON s.scope_id = d.scope_id
                JOIN requests r ON r.case_id = s.case_id
                WHERE o.reported_on > r.as_of
                ORDER BY o.report_id
                """
            ).fetchall()
        ]
        fut_sec_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT DISTINCT sec.report_id
                FROM secondary_reports sec
                JOIN deliveries d ON d.delivery_id = sec.delivery_id
                JOIN case_scopes s ON s.scope_id = d.scope_id
                JOIN requests r ON r.case_id = s.case_id
                WHERE sec.reported_on > r.as_of
                ORDER BY sec.report_id
                """
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=2,
            rule_key="future_outcomes",
            title="Future outcome & secondary snapshots (reported_on > as_of)",
            count=len(fut_out_ids),
            subcounts={
                "future_outcome_reports": len(fut_out_ids),
                "future_secondary_reports": len(fut_sec_ids),
            },
            sample_ids=fut_out_ids,
        )

        # 3. Future-effective ad limits
        fut_eff_lim_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT DISTINCT l.limit_id
                FROM ad_limits l
                JOIN case_scopes s ON s.scope_id = l.scope_id
                JOIN requests r ON r.case_id = s.case_id
                WHERE l.reported_on <= r.as_of AND l.effective_on > r.as_of
                ORDER BY l.limit_id
                """
            ).fetchall()
        ]
        fut_rep_lim_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT DISTINCT l.limit_id
                FROM ad_limits l
                JOIN case_scopes s ON s.scope_id = l.scope_id
                JOIN requests r ON r.case_id = s.case_id
                WHERE l.reported_on > r.as_of
                ORDER BY l.limit_id
                """
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=3,
            rule_key="future_effective_ad_limits",
            title="Future-effective and future-reported ad limits",
            count=len(fut_eff_lim_ids),
            subcounts={
                "reported_le_as_of_effective_gt_as_of": len(fut_eff_lim_ids),
                "reported_gt_as_of": len(fut_rep_lim_ids),
            },
            sample_ids=fut_eff_lim_ids,
        )

        # 4. Placeholder metrics
        ph_rows = conn.execute(
            """
            SELECT report_id, event FROM outcome_reports
            WHERE event IN (?, ?)
               OR LOWER(COALESCE(norm_measurement_definition, '')) LIKE '%dashboard placeholder%'
               OR LOWER(COALESCE(norm_measurement_definition, '')) LIKE '%planning attribution%'
            ORDER BY report_id
            """,
            _PLACEHOLDER_EVENTS,
        ).fetchall()
        _add_rule(
            rules,
            rule_id=4,
            rule_key="placeholder_metrics",
            title="Placeholder metrics (dashboard/planning attribution)",
            count=len(ph_rows),
            subcounts={
                "dashboard_display_count": sum(1 for r in ph_rows if r["event"] == "dashboard_display_count"),
                "planning_deck_credited_outcomes": sum(
                    1 for r in ph_rows if r["event"] == "planning_deck_credited_outcomes"
                ),
            },
            sample_ids=[r["report_id"] for r in ph_rows],
        )

        # 5. Incomplete final-day metrics
        inc_rows = conn.execute(
            """
            SELECT report_id, event FROM outcome_reports
            WHERE event IN (?, ?)
            ORDER BY report_id
            """,
            _PARTIAL_EVENTS,
        ).fetchall()
        _add_rule(
            rules,
            rule_id=5,
            rule_key="incomplete_final_day_metrics",
            title="Incomplete final-day metrics (landing sessions)",
            count=len(inc_rows),
            subcounts={
                "landing_page_session": sum(1 for r in inc_rows if r["event"] == "landing_page_session"),
                "landing_engaged_session": sum(1 for r in inc_rows if r["event"] == "landing_engaged_session"),
            },
            sample_ids=[r["report_id"] for r in inc_rows],
        )

        # 6. Peer-only metrics
        peer_ads = conn.execute("SELECT COUNT(*) FROM ads WHERE ad_source = 'peer'").fetchone()[0]
        peer_dels = conn.execute(
            "SELECT COUNT(*) FROM deliveries d JOIN ads a ON a.ad_id = d.ad_id WHERE a.ad_source = 'peer'"
        ).fetchone()[0]
        peer_out_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT o.report_id FROM outcome_reports o
                JOIN deliveries d ON d.delivery_id = o.delivery_id
                JOIN ads a ON a.ad_id = d.ad_id
                WHERE a.ad_source = 'peer'
                ORDER BY o.report_id
                """
            ).fetchall()
        ]
        peer_sec_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT sec.report_id FROM secondary_reports sec
                JOIN deliveries d ON d.delivery_id = sec.delivery_id
                JOIN ads a ON a.ad_id = d.ad_id
                WHERE a.ad_source = 'peer'
                ORDER BY sec.report_id
                """
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=6,
            rule_key="peer_only_metrics",
            title="Peer-only ads, deliveries, and outcome/secondary metrics",
            count=len(peer_out_ids) + len(peer_sec_ids),
            subcounts={
                "peer_ads": peer_ads,
                "peer_deliveries": peer_dels,
                "peer_outcomes": len(peer_out_ids),
                "peer_secondary": len(peer_sec_ids),
            },
            sample_ids=peer_out_ids[:12] + peer_sec_ids[:12],
        )

        # 7. NULL scope capacities
        null_cap_ids = [
            r[0]
            for r in conn.execute(
                "SELECT scope_id FROM case_scopes WHERE eligible = 1 AND max_spend_usd IS NULL ORDER BY scope_id"
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=7,
            rule_key="null_scope_capacities",
            title="Eligible scopes with NULL max_spend_usd",
            count=len(null_cap_ids),
            sample_ids=null_cap_ids,
        )

        # 8. Zero scope capacities
        elig_cap_rows = conn.execute(
            "SELECT scope_id, max_spend_usd FROM case_scopes WHERE eligible = 1 AND max_spend_usd IS NOT NULL ORDER BY scope_id"
        ).fetchall()
        zero_cap_ids = [
            r["scope_id"]
            for r in elig_cap_rows
            if to_decimal(r["max_spend_usd"], field_name="case_scopes.max_spend_usd") == Decimal("0")
        ]
        _add_rule(
            rules,
            rule_id=8,
            rule_key="zero_scope_capacities",
            title="Eligible scopes with zero max_spend_usd",
            count=len(zero_cap_ids),
            sample_ids=zero_cap_ids,
        )

        # 9. Scope collisions
        col_rows = conn.execute(
            """
            SELECT case_id || ':' || COALESCE(norm_region, '') || ':' || platform || ':' || channel AS grp,
                   COUNT(*) AS cnt
            FROM case_scopes
            WHERE case_id IS NOT NULL
            GROUP BY case_id, norm_region, platform, channel
            HAVING COUNT(*) > 1
            ORDER BY case_id, grp
            """
        ).fetchall()
        _add_rule(
            rules,
            rule_id=9,
            rule_key="scope_collisions",
            title="Scope collisions per (case_id, region, platform, channel)",
            count=len(col_rows),
            subcounts={"colliding_scope_rows": sum(r["cnt"] for r in col_rows)},
            sample_ids=[r["grp"] for r in col_rows],
        )

        # 10. Multiple deliveries per ad and scope
        multi_del_rows = conn.execute(
            """
            SELECT scope_id || ':' || ad_id AS pair_key, COUNT(*) AS cnt
            FROM deliveries
            GROUP BY scope_id, ad_id
            HAVING COUNT(*) > 1
            ORDER BY scope_id, ad_id
            """
        ).fetchall()
        _add_rule(
            rules,
            rule_id=10,
            rule_key="multiple_deliveries_per_ad_and_scope",
            title="Multiple deliveries per (scope_id, ad_id)",
            count=len(multi_del_rows),
            subcounts={"total_deliveries_in_pairs": sum(r["cnt"] for r in multi_del_rows)},
            sample_ids=[r["pair_key"] for r in multi_del_rows],
        )

        # 11. Multi-delivery A/B test arms
        multi_arm_rows = conn.execute(
            """
            SELECT comparison_id || ':' || arm_id AS arm_key, COUNT(*) AS cnt
            FROM ab_tests
            GROUP BY comparison_id, arm_id
            HAVING COUNT(*) > 1
            ORDER BY comparison_id, arm_id
            """
        ).fetchall()
        _add_rule(
            rules,
            rule_id=11,
            rule_key="multi_delivery_ab_test_arms",
            title="A/B test arms spanning multiple deliveries",
            count=len(multi_arm_rows),
            subcounts={"total_arm_delivery_links": sum(r["cnt"] for r in multi_arm_rows)},
            sample_ids=[r["arm_key"] for r in multi_arm_rows],
        )

        # 12. Missing media paths
        missing_on_disk = conn.execute(
            "SELECT COUNT(*) FROM ad_media WHERE exists_on_disk = 0"
        ).fetchone()[0]
        unsafe_media = conn.execute("SELECT COUNT(*) FROM ad_media WHERE path_safe = 0").fetchone()[0]
        missing_or_invalid_ads = [
            r[0]
            for r in conn.execute(
                "SELECT ad_id FROM ads WHERE media_status = 'missing_or_invalid' ORDER BY ad_id"
            ).fetchall()
        ]
        empty_text_only_ads = [
            r[0]
            for r in conn.execute(
                "SELECT ad_id FROM ads WHERE media_status = 'empty_text_only' ORDER BY ad_id"
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=12,
            rule_key="missing_media_paths",
            title="Empty or missing/invalid media paths",
            count=len(empty_text_only_ads) + len(missing_or_invalid_ads),
            subcounts={
                "empty_text_only_ads": len(empty_text_only_ads),
                "missing_or_invalid_ads": len(missing_or_invalid_ads),
                "missing_on_disk_assets": missing_on_disk,
                "unsafe_media_assets": unsafe_media,
            },
            sample_ids=missing_or_invalid_ads + empty_text_only_ads,
        )

        # 13. Text-only ads & carousel ads
        text_only_ids = [
            r[0]
            for r in conn.execute(
                """
                SELECT a.ad_id FROM ads a
                WHERE NOT EXISTS (SELECT 1 FROM ad_media m WHERE m.ad_id = a.ad_id)
                ORDER BY a.ad_id
                """
            ).fetchall()
        ]
        carousel_ids = [
            r[0]
            for r in conn.execute("SELECT ad_id FROM ads WHERE is_carousel = 1 ORDER BY ad_id").fetchall()
        ]
        carousel_assets_count = conn.execute(
            """
            SELECT COUNT(*) FROM ad_media m
            JOIN ads a ON a.ad_id = m.ad_id
            WHERE a.is_carousel = 1
            """
        ).fetchone()[0]
        _add_rule(
            rules,
            rule_id=13,
            rule_key="text_only_ads",
            title="Text-only ads (media_assets == []) and carousel ads",
            count=len(text_only_ids),
            subcounts={
                "text_only_ads": len(text_only_ids),
                "carousel_ads": len(carousel_ids),
                "carousel_media_assets": carousel_assets_count,
            },
            sample_ids=text_only_ids + carousel_ids,
        )

        # 14. NULL ad copy
        null_copy_ids = [
            r[0]
            for r in conn.execute(
                "SELECT ad_id FROM ads WHERE raw_ad_copy IS NULL OR has_ad_copy = 0 ORDER BY ad_id"
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=14,
            rule_key="null_ad_copy",
            title="Ads with NULL or empty ad_copy",
            count=len(null_copy_ids),
            sample_ids=null_copy_ids,
        )

        # 15. NULL CTA
        null_cta_ids = [
            r[0]
            for r in conn.execute(
                "SELECT ad_id FROM ads WHERE raw_cta IS NULL OR has_cta = 0 ORDER BY ad_id"
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=15,
            rule_key="null_cta",
            title="Ads with NULL or empty CTA",
            count=len(null_cta_ids),
            sample_ids=null_cta_ids,
        )

        # 16. Missing language tags
        null_lang_ids = [
            r[0]
            for r in conn.execute(
                "SELECT scope_id FROM case_scopes WHERE raw_language IS NULL ORDER BY scope_id"
            ).fetchall()
        ]
        _add_rule(
            rules,
            rule_id=16,
            rule_key="missing_language_tags",
            title="Scopes with NULL language tag (never inferred)",
            count=len(null_lang_ids),
            sample_ids=null_lang_ids,
        )

        # 17. Missing or invalid IDs / orphan references
        invalid_ids_total, invalid_subcounts, invalid_samples = _count_invalid_ids_and_orphans(conn)
        _add_rule(
            rules,
            rule_id=17,
            rule_key="missing_or_invalid_ids",
            title="Missing/orphan references or malformed canonical IDs",
            count=invalid_ids_total,
            subcounts=invalid_subcounts,
            sample_ids=invalid_samples,
        )

        # 18. Date / numeric / punctuation normalization counts
        age_norm = conn.execute(
            "SELECT COUNT(*) FROM case_scopes WHERE raw_age_band IS NOT NULL AND raw_age_band != norm_age_band"
        ).fetchone()[0]
        reg_norm = conn.execute(
            "SELECT COUNT(*) FROM case_scopes WHERE raw_region IS NOT NULL AND raw_region != norm_region"
        ).fetchone()[0]
        lang_norm = conn.execute(
            "SELECT COUNT(*) FROM case_scopes WHERE raw_language IS NOT NULL AND raw_language != norm_language"
        ).fetchone()[0]
        copy_norm = conn.execute(
            "SELECT COUNT(*) FROM ads WHERE raw_ad_copy IS NOT NULL AND raw_ad_copy != norm_ad_copy"
        ).fetchone()[0]
        q_norm = conn.execute(
            "SELECT COUNT(*) FROM requests WHERE raw_question != norm_question"
        ).fetchone()[0]
        bad_dates = _count_invalid_dates(conn)
        norm_total = age_norm + reg_norm + lang_norm + copy_norm + q_norm + len(carousel_ids)
        _add_rule(
            rules,
            rule_id=18,
            rule_key="normalization_counts",
            title="Date, numeric, Unicode punctuation, and carousel normalization counts",
            count=norm_total,
            subcounts={
                "age_band_normalized": age_norm,
                "region_normalized": reg_norm,
                "language_normalized": lang_norm,
                "ad_copy_normalized": copy_norm,
                "question_normalized": q_norm,
                "carousel_media_splits": len(carousel_ids),
                "invalid_iso_dates": bad_dates,
            },
            sample_ids=carousel_ids,
        )
    finally:
        conn.close()

    return DataQualityReport(
        cache_dir=str(resolved_cache),
        db_path=str(db_path),
        generated_at=utc_now_iso(),
        dataset_totals=totals,
        duplicate_outcome_snapshot_groups=dup_out_groups,
        duplicate_outcome_extra_rows=dup_out_extra,
        duplicate_secondary_snapshot_groups=dup_sec_groups,
        duplicate_secondary_extra_rows=dup_sec_extra,
        future_outcomes_count=len(fut_out_ids),
        future_secondary_reports_count=len(fut_sec_ids),
        future_effective_ad_limits_count=len(fut_eff_lim_ids),
        future_reported_ad_limits_count=len(fut_rep_lim_ids),
        placeholder_metrics_count=len(ph_rows),
        incomplete_final_day_metrics_count=len(inc_rows),
        peer_only_ads_count=peer_ads,
        peer_only_deliveries_count=peer_dels,
        peer_only_outcome_reports_count=len(peer_out_ids),
        peer_only_secondary_reports_count=len(peer_sec_ids),
        null_scope_capacities_count=len(null_cap_ids),
        zero_scope_capacities_count=len(zero_cap_ids),
        scope_collisions_count=len(col_rows),
        multi_delivery_scope_ad_pairs_count=len(multi_del_rows),
        multi_delivery_ab_arms_count=len(multi_arm_rows),
        missing_media_paths_count=len(empty_text_only_ads) + len(missing_or_invalid_ads),
        text_only_ads_count=len(text_only_ids),
        carousel_ads_count=len(carousel_ids),
        null_ad_copy_count=len(null_copy_ids),
        null_cta_count=len(null_cta_ids),
        missing_language_tags_count=len(null_lang_ids),
        invalid_or_orphan_ids_count=invalid_ids_total,
        normalization_adjustments_count=norm_total,
        rules=rules,
    )
