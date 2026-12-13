"""Tests for incremental ingestion, manifest caching, and no-repeat behavior."""

from __future__ import annotations

import shutil
from pathlib import Path

from data_foundation.config import DATASET_DIR
from data_foundation.ingestion import sync_dataset


def test_incremental_sync_skips_unchanged_and_updates_only_changed(tmp_path: Path):
    ds_copy = tmp_path / "dataset"
    cache_dir = tmp_path / ".data_cache"

    # Copy dataset into temp sandbox so real dataset/ is never touched
    shutil.copytree(DATASET_DIR, ds_copy)

    # 1. Initial build processes everything
    first = sync_dataset(dataset_dir=ds_copy, cache_dir=cache_dir)
    assert first.status == "full_build"
    assert first.schema_validation_passed is True
    assert len(first.reprocessed_sources) == first.checked_files
    assert first.media_validation_summary["unsafe_assets"] == 0
    assert first.media_validation_summary["missing_assets"] == 0
    assert first.media_validation_summary["carousel_ads"] == 6
    assert first.media_validation_summary["text_only_ads"] == 8

    # 2. Second run on unchanged data must skip everything
    second = sync_dataset(dataset_dir=ds_copy, cache_dir=cache_dir)
    assert second.status == "skipped_unchanged"
    assert second.reprocessed_sources == []
    assert len(second.skipped_sources) == first.checked_files

    # 3. Modify ONE brief file; only that brief should be reprocessed
    brief_path = ds_copy / "campaign_briefs" / "amazon.md"
    brief_path.write_text(brief_path.read_text(encoding="utf-8") + "\n<!-- refreshed -->\n", encoding="utf-8")
    third = sync_dataset(dataset_dir=ds_copy, cache_dir=cache_dir)
    assert third.status == "incremental_update"
    assert third.reprocessed_sources == ["campaign_briefs/amazon.md"]
    assert len(third.skipped_sources) == first.checked_files - 1

    # 4. Fourth run immediately after should skip again
    fourth = sync_dataset(dataset_dir=ds_copy, cache_dir=cache_dir)
    assert fourth.status == "skipped_unchanged"
    assert fourth.reprocessed_sources == []
