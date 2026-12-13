"""Unit tests for Section 3 normalization, missing-value rules, Decimal, and media safety."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from data_foundation.config import DATASET_DIR, MEDIA_DIR
from data_foundation.normalizer import (
    normalize_age_band,
    normalize_categorical,
    normalize_language_tag,
    normalize_matching_text,
    split_media_paths,
    to_decimal,
    validate_media_asset_path,
)


def test_normalize_dashes_and_age_bands():
    assert normalize_age_band("18–24") == "18-24"
    assert normalize_age_band("25 — 44") == "25-44"
    assert normalize_age_band("55 +") == "55+"
    assert normalize_categorical("Dallas–Fort Worth") == "Dallas-Fort Worth"
    assert normalize_age_band(None) is None


def test_normalize_matching_text_preserves_semantics():
    raw = "  “Order ahead” — Dunkin’\u00a0app  "
    assert normalize_matching_text(raw) == '"Order ahead" - Dunkin\' app'
    assert normalize_matching_text(None) is None


def test_normalize_language_tag_does_not_infer_missing_or_region():
    assert normalize_language_tag(None) is None
    assert normalize_language_tag("  ") is None
    assert normalize_language_tag("en") == "en"
    assert normalize_language_tag("vi") == "vi"
    assert normalize_language_tag("en_us") == "en-US"
    assert normalize_language_tag("zh-hans-cn") == "zh-Hans-CN"


def test_split_media_paths_carousels_and_empty():
    assert split_media_paths("") == []
    assert split_media_paths(None) == []
    multi = "media/a/1.jpg\r\nmedia/a/2.jpg\nmedia/a/3.jpg"
    assert split_media_paths(multi) == ["media/a/1.jpg", "media/a/2.jpg", "media/a/3.jpg"]


def test_validate_media_asset_path_guards_traversal_and_verifies_files():
    good = validate_media_asset_path(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        dataset_dir=DATASET_DIR,
        media_dir=MEDIA_DIR,
    )
    assert good["path_safe"] is True
    assert good["exists"] is True
    assert good["media_type"] == "video"

    for evil in (
        "../problem_statement.md",
        "media/../../AGENTS.md",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "marketing_requests.csv",
        "media/bad\x00.jpg",
    ):
        res = validate_media_asset_path(evil, dataset_dir=DATASET_DIR, media_dir=MEDIA_DIR)
        assert res["path_safe"] is False
        assert res["exists"] is False


def test_to_decimal_exactness():
    assert to_decimal("135.0") == Decimal("135.0")
    assert to_decimal("0.55") + to_decimal("0.45") == Decimal("1.00")
    assert to_decimal("") is None
    assert to_decimal(None) is None
    with pytest.raises(ValueError):
        to_decimal("not-a-number")
