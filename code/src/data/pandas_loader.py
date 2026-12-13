"""Pandas tabular loaders and exact-Decimal aggregation helpers over normalized.sqlite."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd

from data_foundation.ingestion import sync_dataset
from data_foundation.normalizer import to_decimal
from src.config import get_settings

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "requests",
        "sample_outputs",
        "campaign_briefs",
        "ads",
        "ad_media",
        "case_scopes",
        "deliveries",
        "ad_limits",
        "outcome_reports",
        "secondary_reports",
        "ab_tests",
        "video_segment_metrics",
        "media_files",
    }
)

_DECIMAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "requests": ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"),
    "campaign_briefs": ("total_budget_usd", "testing_allowance_usd"),
    "case_scopes": ("max_spend_usd",),
    "deliveries": ("spend_usd",),
    "ad_limits": ("max_spend_usd",),
}

_BOOL_INT_COLUMNS: dict[str, tuple[str, ...]] = {
    "ads": ("has_ad_copy", "has_cta", "is_carousel"),
    "ad_media": ("path_safe", "exists_on_disk"),
    "case_scopes": ("eligible",),
}


def _convert_decimal_col(series: pd.Series, field_name: str) -> pd.Series:
    return series.map(lambda v: to_decimal(v, field_name=field_name) if pd.notna(v) else None)


def _convert_bool_col(series: pd.Series) -> pd.Series:
    return series.map(lambda v: bool(int(v)) if pd.notna(v) else None)


def _apply_table_types(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    for col in _DECIMAL_COLUMNS.get(table_name, ()):
        if col in df.columns:
            df[col] = _convert_decimal_col(df[col], f"{table_name}.{col}")
    for col in _BOOL_INT_COLUMNS.get(table_name, ()):
        if col in df.columns:
            df[col] = _convert_bool_col(df[col])
    return df


class PandasAnalyticsLoader:
    """Safe Pandas DataFrame loader preserving Decimal precision over normalized.sqlite."""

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

    def _query(self, sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
        conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            return pd.read_sql_query(sql, conn, params=list(params))
        finally:
            conn.close()

    def _empty_table_frame(self, table_name: str) -> pd.DataFrame:
        if table_name not in ALLOWED_TABLES:
            raise ValueError(f"Table {table_name!r} is not in allowlisted normalized tables")
        df = self._query(f'SELECT * FROM "{table_name}" WHERE 1 = 0')
        return _apply_table_types(df, table_name)

    def load_table(self, table_name: str) -> pd.DataFrame:
        """Load any allowlisted table with exact Decimal and boolean conversions."""
        if table_name not in ALLOWED_TABLES:
            raise ValueError(f"Table {table_name!r} is not in allowlisted normalized tables")
        df = self._query(f'SELECT * FROM "{table_name}"')
        return _apply_table_types(df, table_name)

    def load_requests(self, dataset_split: str | None = None) -> pd.DataFrame:
        if dataset_split is None:
            df = self._query("SELECT * FROM requests ORDER BY case_id")
        else:
            df = self._query(
                "SELECT * FROM requests WHERE dataset_split = ? ORDER BY case_id",
                (dataset_split,),
            )
        return _apply_table_types(df, "requests")

    def load_case_scopes(self, case_id: str | None = None) -> pd.DataFrame:
        if case_id is None:
            df = self._query("SELECT * FROM case_scopes ORDER BY scope_id")
        else:
            df = self._query(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            )
        return _apply_table_types(df, "case_scopes")

    def load_ads(self, campaign_id: str | None = None) -> pd.DataFrame:
        if campaign_id is None:
            df = self._query("SELECT * FROM ads ORDER BY ad_id")
        else:
            df = self._query(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            )
        return _apply_table_types(df, "ads")

    def load_deliveries(
        self,
        *,
        case_id: str | None = None,
        scope_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if case_id is not None:
            df = self._query(
                """
                SELECT d.* FROM deliveries d
                JOIN case_scopes s ON s.scope_id = d.scope_id
                WHERE s.case_id = ?
                ORDER BY d.delivery_id
                """,
                (case_id,),
            )
        elif scope_ids is not None:
            if not scope_ids:
                return self._empty_table_frame("deliveries")
            placeholders = ",".join("?" for _ in scope_ids)
            df = self._query(
                f"SELECT * FROM deliveries WHERE scope_id IN ({placeholders}) ORDER BY delivery_id",
                list(scope_ids),
            )
        else:
            df = self._query("SELECT * FROM deliveries ORDER BY delivery_id")
        return _apply_table_types(df, "deliveries")

    def load_outcome_reports(self, delivery_ids: Sequence[str] | None = None) -> pd.DataFrame:
        if delivery_ids is None:
            return self._query("SELECT * FROM outcome_reports ORDER BY reported_on, report_id")
        if not delivery_ids:
            return self._empty_table_frame("outcome_reports")
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) ORDER BY reported_on, report_id",
            list(delivery_ids),
        )

    def load_secondary_reports(self, delivery_ids: Sequence[str] | None = None) -> pd.DataFrame:
        if delivery_ids is None:
            return self._query("SELECT * FROM secondary_reports ORDER BY reported_on, report_id")
        if not delivery_ids:
            return self._empty_table_frame("secondary_reports")
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) ORDER BY reported_on, report_id",
            list(delivery_ids),
        )

    def load_ad_limits(self, scope_ids: Sequence[str] | None = None) -> pd.DataFrame:
        if scope_ids is None:
            df = self._query("SELECT * FROM ad_limits ORDER BY effective_on, reported_on, limit_id")
        elif not scope_ids:
            return self._empty_table_frame("ad_limits")
        else:
            placeholders = ",".join("?" for _ in scope_ids)
            df = self._query(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) ORDER BY effective_on, reported_on, limit_id",
                list(scope_ids),
            )
        return _apply_table_types(df, "ad_limits")

    def load_case_deliveries_frame(
        self,
        case_id: str,
        *,
        as_of: str | None = None,
    ) -> pd.DataFrame:
        """Load case deliveries joined with scope eligibility and ad catalog metadata."""
        params: list[Any] = [case_id]
        cutoff_clause = ""
        if as_of is not None:
            cutoff_clause = "AND d.delivery_date <= ?"
            params.append(as_of)

        df = self._query(
            f"""
            SELECT
                d.delivery_id,
                d.scope_id,
                d.ad_id,
                d.delivery_date,
                d.impressions,
                d.clicks,
                d.interactions,
                d.video_starts,
                d.spend_usd,
                s.country,
                s.raw_region,
                s.norm_region,
                s.platform,
                s.channel,
                s.norm_language,
                s.norm_age_band,
                s.eligible,
                s.max_spend_usd AS scope_max_spend_usd,
                a.campaign_id,
                a.ad_source,
                a.norm_brand,
                a.norm_cta,
                a.media_status,
                a.is_carousel
            FROM deliveries d
            JOIN case_scopes s ON s.scope_id = d.scope_id
            JOIN ads a ON a.ad_id = d.ad_id
            WHERE s.case_id = ? {cutoff_clause}
            ORDER BY d.scope_id, d.ad_id, d.delivery_id
            """,
            params,
        )
        if not df.empty:
            df["spend_usd"] = _convert_decimal_col(df["spend_usd"], "deliveries.spend_usd")
            df["scope_max_spend_usd"] = _convert_decimal_col(
                df["scope_max_spend_usd"], "case_scopes.max_spend_usd"
            )
            df["eligible"] = _convert_bool_col(df["eligible"])
            df["is_carousel"] = _convert_bool_col(df["is_carousel"])
        return df

    def summarize_case_deliveries(
        self,
        case_id: str,
        *,
        as_of: str | None = None,
    ) -> pd.DataFrame:
        """Summarize delivery exposure and Decimal spend per (scope_id, ad_id)."""
        df = self.load_case_deliveries_frame(case_id, as_of=as_of)
        columns = [
            "scope_id",
            "ad_id",
            "eligible",
            "delivery_count",
            "delivery_ids",
            "total_impressions",
            "total_clicks",
            "ctr_pct",
            "total_spend_usd",
        ]
        if df.empty:
            return pd.DataFrame(columns=columns)

        rows: list[dict[str, Any]] = []
        for (scope_id, ad_id), group in df.groupby(["scope_id", "ad_id"], sort=True):
            impr = int(group["impressions"].sum())
            clicks = int(group["clicks"].sum())
            spend = sum((v for v in group["spend_usd"] if v is not None), Decimal("0"))
            ctr = (
                ((Decimal(clicks) / Decimal(impr)) * Decimal("100")).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                if impr > 0
                else None
            )
            raw_eligible = group["eligible"].iloc[0]
            eligible_val = None if pd.isna(raw_eligible) else bool(raw_eligible)
            rows.append(
                {
                    "scope_id": scope_id,
                    "ad_id": ad_id,
                    "eligible": eligible_val,
                    "delivery_count": int(len(group)),
                    "delivery_ids": list(group["delivery_id"]),
                    "total_impressions": impr,
                    "total_clicks": clicks,
                    "ctr_pct": ctr,
                    "total_spend_usd": spend,
                }
            )
        return pd.DataFrame(rows, columns=columns)
