"""TDD tests for Task 1: config, exact prompts, canonical models, SQLAlchemy/Pandas, temporal audit, and quality report."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

import imageio_ffmpeg
import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings, load_prompt
from src.data import (
    ABTest,
    ABTestArm,
    AdLimit,
    Advertisement,
    Allocation,
    CampaignBrief,
    CampaignRule,
    CaseScope,
    DataQualityReport,
    Decision,
    Delivery,
    EvidenceRecord,
    MarketingRequest,
    MediaAsset,
    OutcomeReport,
    PandasAnalyticsLoader,
    ReportVersionResolver,
    SecondaryMetric,
    SQLAlchemyRepository,
    ValidationResult,
    VideoSegmentMetric,
    build_data_quality_report,
    to_evidence_records,
)


def test_settings_resolves_ffmpeg_and_repo_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FFMPEG_PATH", "")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret-do-not-leak")
    settings = get_settings()

    assert isinstance(settings, Settings)
    assert settings.ffmpeg_path == imageio_ffmpeg.get_ffmpeg_exe()
    assert Path(settings.ffmpeg_path).is_file()
    assert settings.dataset_dir.is_dir()
    assert (settings.cache_dir / "normalized.sqlite").is_file()
    assert "test-secret-do-not-leak" not in repr(settings)

    monkeypatch.setenv("FFMPEG_PATH", "C:/custom/ffmpeg.exe")
    overridden = get_settings()
    assert overridden.ffmpeg_path == "C:/custom/ffmpeg.exe"


def test_load_prompt_exact_policies_and_safety():
    sys_prompt = load_prompt("system_prompt")
    assert sys_prompt.startswith("You are a Marketing Campaign Decision Agent.")
    for section in (
        "EXECUTION POLICY:",
        "DATA POLICY:",
        "METRIC POLICY:",
        "MEDIA POLICY:",
        "FINANCIAL POLICY:",
        "TOOL POLICY:",
        "DECISION POLICY:",
        "OUTPUT POLICY:",
    ):
        assert section in sys_prompt
    assert sys_prompt.endswith(
        "Return concise decision explanations, evidence references, validation results, and warnings only when allowed by the output contract."
    )

    img_prompt = load_prompt("image_analysis_prompt.txt")
    assert img_prompt.startswith("You are a multimodal advertising creative analyst.")
    assert img_prompt.endswith("Return only the requested structured JSON.")

    vid_prompt = load_prompt("video_analysis_prompt")
    assert vid_prompt.startswith("You are a multimodal video advertising analyst.")
    assert vid_prompt.endswith("Return structured JSON only.")

    with pytest.raises(ValueError):
        load_prompt("../config.py")
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_prompt")


def test_canonical_17_pydantic_models_validate():
    req = MarketingRequest(
        case_id="case_01",
        dataset_split="sample",
        campaign_id="campaign_01",
        raw_question="How should we allocate $180?",
        norm_question="How should we allocate $180?",
        as_of="2026-01-30",
        decision_deadline="2026-02-05",
        budget_usd=Decimal("180.00"),
        objective="cost_per_outcome",
        success_event="fulfilled_first_order",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10.0"),
    )
    assert req.budget_usd == Decimal("180.00")

    brief = CampaignBrief(
        campaign_id="campaign_01",
        brief_file="01_starbucks.md",
        title="Starbucks",
        about="Coffee pickup app",
        primary_metric_text="Cost per outcome",
        qualifying_outcome_text="Fulfilled first order",
        total_budget_text="USD 180",
        total_budget_usd=Decimal("180"),
        testing_allowance_text="USD 40",
        testing_allowance_usd=Decimal("40"),
        decision_deadline_text="2026-02-05",
        raw_markdown="# Starbucks",
    )
    scope = CaseScope(
        scope_id="scope_110",
        case_id="case_01",
        country="US",
        raw_region="Seattle",
        norm_region="Seattle",
        raw_audience="Coffee Buyers",
        norm_audience="Coffee Buyers",
        platform="Meta",
        channel="Reels",
        raw_age_band="25\u201344",
        norm_age_band="25-44",
        eligible=True,
        max_spend_usd=Decimal("55.0"),
    )
    asset = MediaAsset(
        ad_id="ad_12",
        carousel_index=0,
        raw_path="media/starbucks/img.jpg",
        norm_path="media/starbucks/img.jpg",
        media_type="image",
        path_safe=True,
        exists_on_disk=True,
        file_size_bytes=1024,
    )
    ad = Advertisement(
        ad_id="ad_12",
        campaign_id="campaign_01",
        ad_source="campaign",
        raw_brand="Starbucks",
        norm_brand="Starbucks",
        raw_ad_copy="Order ahead",
        norm_ad_copy="Order ahead",
        has_ad_copy=True,
        raw_cta="Order Now",
        norm_cta="Order Now",
        has_cta=True,
        raw_media_path="media/starbucks/img.jpg",
        media_status="present",
        is_carousel=False,
        media_assets=[asset],
    )
    delivery = Delivery(
        delivery_id="delivery_01",
        scope_id="scope_110",
        ad_id="ad_12",
        delivery_date="2026-01-20",
        impressions=1000,
        clicks=50,
        spend_usd=Decimal("45.00"),
    )
    outcome = OutcomeReport(
        report_id="outcome-report_01",
        delivery_id="delivery_01",
        event="fulfilled_first_order",
        stage="outcome",
        count=5,
        reported_on="2026-01-25",
        status="confirmed",
    )
    secondary = SecondaryMetric(
        report_id="secondary-report_01",
        delivery_id="delivery_01",
        metric="seven_day_uninstall_rate",
        numerator=1,
        denominator=25,
        window_days=7,
        reported_on="2026-01-26",
        rate_pct=Decimal("4.00"),
        status="confirmed",
        meets_limit=True,
    )
    limit = AdLimit(
        limit_id="ad-limit_01",
        scope_id="scope_110",
        ad_id="ad_12",
        max_spend_usd=Decimal("55.0"),
        remaining_capacity=12,
        effective_on="2026-01-20",
        reported_on="2026-01-20",
        raw_reason="Cap $55",
        norm_reason="Cap $55",
    )
    arm = ABTestArm(
        comparison_id="ab-test_01",
        arm_id="arm_01",
        delivery_ids=["delivery_01"],
        raw_assignment_method="Random split",
        norm_assignment_method="Random split",
        raw_changed_element="video vs text",
        norm_changed_element="video vs text",
        raw_held_fixed="audience",
        norm_held_fixed="audience",
        reported_on="2026-01-26",
    )
    ab_test = ABTest(
        comparison_id="ab-test_01",
        reported_on="2026-01-26",
        arms=[arm],
        poolability_status="single_delivery",
    )
    vsm = VideoSegmentMetric(
        segment_report_id="video-segment_01",
        delivery_id="delivery_01",
        segment_start_ms=0,
        segment_end_ms=3000,
        playbacks_at_start=100,
        playbacks_at_end=80,
        cta_clicks=5,
        reported_on="2026-01-25",
    )
    rule = CampaignRule(
        rule_id="rule_01",
        case_id="case_01",
        campaign_id="campaign_01",
        source_id="case_01",
        rule_type="objective",
        description="Minimize cost per fulfilled first order",
    )
    ev = EvidenceRecord(
        source_id="outcome-report_01",
        record_type="outcome_report",
        detail="5 confirmed fulfilled first orders",
        reported_on="2026-01-25",
    )
    alloc = Allocation(
        ad_variant_id="ad_12",
        scope_id="scope_110",
        allocation_usd=Decimal("55"),
    )
    assert alloc.to_output_dict() == {
        "ad_variant_id": "ad_12",
        "scope": {"scope_id": "scope_110"},
        "allocation_usd": 55,
    }
    val_res = ValidationResult(
        valid=True,
        gate_results={"Eligibility": True, "Schema": True},
        checked_source_ids=["scope_110", "ad_12"],
    )
    decision = Decision(
        case_id="case_01",
        allocations=[alloc],
        unallocated_budget_usd=Decimal("125"),
        evidence_refs=[ev],
        rationale="Allocated $55 within cap.",
        validation=val_res,
    )
    assert brief.campaign_id == "campaign_01"
    assert scope.norm_age_band == "25-44"
    assert ad.media_assets[0].exists_on_disk is True
    assert delivery.spend_usd == Decimal("45.00")
    assert outcome.count == 5
    assert secondary.rate_pct == Decimal("4.00")
    assert limit.remaining_capacity == 12
    assert ab_test.arms[0].arm_id == "arm_01"
    assert vsm.playbacks_at_end == 80
    assert rule.rule_type == "objective"
    assert decision.validation and decision.validation.valid is True


def test_sqlalchemy_repository_reads_case_01_and_carousels():
    settings = get_settings()
    with SQLAlchemyRepository(db_path=settings.normalized_db_path) as repo:
        req = repo.get_request("case_01")
        assert req.budget_usd == Decimal("180.0")
        assert req.objective == "cost_per_outcome"

        brief = repo.get_campaign_brief(req.campaign_id)
        assert brief.campaign_id == req.campaign_id

        scopes = repo.get_case_scopes("case_01")
        by_scope = {s.scope_id: s for s in scopes}
        assert "scope_110" in by_scope
        assert by_scope["scope_110"].eligible is True
        assert by_scope["scope_110"].norm_language is None
        assert "scope_29" in by_scope

        deliveries = repo.get_deliveries_for_case("case_01")
        assert len(deliveries) >= 2
        assert all(isinstance(d.spend_usd, Decimal) for d in deliveries)

        ad104 = repo.get_ad("ad_104")
        assert ad104.is_carousel is True
        assert len(ad104.media_assets) == 3
        assert all(a.exists_on_disk and a.path_safe for a in ad104.media_assets)


def test_pandas_analytics_loader_preserves_decimals_and_blocks_bad_tables():
    settings = get_settings()
    loader = PandasAnalyticsLoader(db_path=settings.normalized_db_path)

    df_sample = loader.load_requests("sample")
    assert len(df_sample) == 37
    assert all(isinstance(v, Decimal) for v in df_sample["budget_usd"])

    df_del = loader.load_case_deliveries_frame("case_01", as_of="2026-06-05")
    assert len(df_del) == 4
    assert "spend_usd" in df_del.columns
    assert all(isinstance(v, Decimal) for v in df_del["spend_usd"])

    df_early = loader.load_case_deliveries_frame("case_01", as_of="2026-05-26")
    assert set(df_early["delivery_id"]) == {"delivery_01", "delivery_02"}

    df_summary = loader.summarize_case_deliveries("case_01", as_of="2026-06-05")
    assert {"scope_id", "ad_id", "delivery_count", "total_spend_usd"}.issubset(df_summary.columns)
    assert len(df_summary) == 4

    with pytest.raises(ValueError):
        loader.load_table("ads; DROP TABLE ads")


def test_report_version_resolver_precedence():
    settings = get_settings()
    resolver = ReportVersionResolver()

    with SQLAlchemyRepository(db_path=settings.normalized_db_path) as repo:
        outcomes = repo.get_outcome_reports(["delivery_1061"])
        limits_case62 = repo.get_ad_limits(["scope_674"])

    # At as_of=2026-01-30: signed reconciliation outcome-report_2200 (2026-01-28, count=13)
    # must defeat operational dashboard export outcome-report_5211 (2026-01-29, count=27)
    res_0130 = resolver.resolve_outcome_reports(outcomes, as_of="2026-01-30")
    selected_by_event = {r.event: r for r in res_0130.selected}
    target = selected_by_event["confirmed_eligible_kit_request"]
    assert target.report_id == "outcome-report_2200"
    assert target.count == 13
    assert target.is_reconciled is True

    decisions = {d.source_id: d for d in res_0130.row_decisions}
    assert decisions["outcome-report_2200"].status == "included"
    assert decisions["outcome-report_5211"].status == "superseded"
    assert decisions["outcome-report_5211"].superseded_by == "outcome-report_2200"
    assert "tier" in decisions["outcome-report_5211"].reason.lower()
    assert decisions["outcome-report_2197"].status == "superseded"
    assert decisions["outcome-report_2197"].superseded_by == "outcome-report_2200"
    assert decisions["outcome-report_2196"].status == "included"

    # At earlier as_of=2026-01-27: 2200 and 5211 are future-reported and excluded; 2197 wins
    res_0127 = resolver.resolve_outcome_reports(outcomes, as_of="2026-01-27")
    dec_0127 = {d.source_id: d for d in res_0127.row_decisions}
    assert dec_0127["outcome-report_2200"].status == "excluded_future_reported"
    assert dec_0127["outcome-report_5211"].status == "excluded_future_reported"
    assert dec_0127["outcome-report_2197"].status == "included"

    # Check effective_on vs reported_on ad_limits precedence on scope_674 (case_62, as_of=2026-04-06)
    with SQLAlchemyRepository(db_path=settings.normalized_db_path) as repo:
        req62 = repo.get_request("case_62")
        case01_audit = resolver.audit_case(repo, "case_01")
    lim_res = resolver.resolve_ad_limits(limits_case62, as_of=req62.as_of)
    lim_dec = {d.source_id: d for d in lim_res.row_decisions}
    assert lim_dec["ad-limit_138"].status == "included"
    assert lim_dec["ad-limit_139"].status == "held_upcoming_not_effective"
    assert [lim.limit_id for lim in lim_res.active] == ["ad-limit_138"]
    assert [lim.limit_id for lim in lim_res.upcoming] == ["ad-limit_139"]

    assert case01_audit.case_id == "case_01"
    assert len(case01_audit.deliveries) == 4
    ev_records = to_evidence_records(case01_audit.all_row_decisions)
    assert len(ev_records) == len(case01_audit.all_row_decisions)
    assert any(ev.included and ev.source_id == "delivery_01" for ev in ev_records)


def test_build_data_quality_report_exact_18_rules():
    settings = get_settings()
    report = build_data_quality_report(settings.cache_dir)
    assert isinstance(report, DataQualityReport)
    assert len(report.rules) == 18

    assert report.duplicate_outcome_snapshot_groups == 167
    assert report.duplicate_secondary_snapshot_groups == 76
    assert report.future_outcomes_count == 54
    assert report.future_secondary_reports_count == 71
    assert report.future_effective_ad_limits_count == 68
    assert report.future_reported_ad_limits_count == 116
    assert report.placeholder_metrics_count == 54
    assert report.incomplete_final_day_metrics_count == 39
    assert report.peer_only_ads_count == 14
    assert report.peer_only_deliveries_count == 45
    assert report.null_scope_capacities_count == 80
    assert report.zero_scope_capacities_count == 29
    assert report.scope_collisions_count == 126
    assert report.multi_delivery_scope_ad_pairs_count == 10
    assert report.multi_delivery_ab_arms_count == 14
    assert report.carousel_ads_count == 6
    assert report.text_only_ads_count == 8
    assert report.null_ad_copy_count == 3
    assert report.null_cta_count == 18
    assert report.missing_language_tags_count == 2
    assert report.invalid_or_orphan_ids_count == 0
    assert report.rules["normalization_counts"].subcounts["age_band_normalized"] == 34
    assert "##" in report.to_markdown()


def test_load_env_files_reads_temporary_env_and_redacted_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "NVIDIA_MAIN_MODEL=custom/test-model\nLLM_TIMEOUT_SECONDS=99\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("NVIDIA_MAIN_MODEL", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    settings = get_settings(env_file=env_file)
    assert settings.nvidia_main_model == "custom/test-model"
    assert settings.llm_timeout_seconds == 99

    summary = settings.redacted_summary()
    assert isinstance(summary["nvidia_api_key_set"], bool)
    assert all(isinstance(v, (str, int, bool)) for v in summary.values())


def test_allocation_nested_scope_rounding_and_validation_guard():
    alloc = Allocation.model_validate(
        {
            "ad_variant_id": "ad_12",
            "scope": {"scope_id": "scope_110", "region": "Seattle"},
            "allocation_usd": "55.126",
        }
    )
    assert alloc.scope_id == "scope_110"
    assert alloc.scope_details == {"region": "Seattle"}
    assert alloc.to_output_dict() == {
        "ad_variant_id": "ad_12",
        "scope": {"scope_id": "scope_110", "region": "Seattle"},
        "allocation_usd": 55.13,
    }

    whole = Allocation(ad_variant_id="ad_12", scope_id="scope_110", allocation_usd=Decimal("55.001"))
    assert whole.to_output_dict()["allocation_usd"] == 55

    with pytest.raises(ValidationError):
        Allocation.model_validate(
            {
                "ad_variant_id": "ad_12",
                "scope": {"region": "Seattle"},
                "allocation_usd": 10,
            }
        )


def test_sqlalchemy_repository_ab_tests_peer_scopes_and_sample_output():
    settings = get_settings()
    with SQLAlchemyRepository(db_path=settings.normalized_db_path) as repo:
        ab_tests = repo.get_ab_tests(["delivery_540", "delivery_541"])
        assert len(ab_tests) == 1
        ab219 = ab_tests[0]
        assert ab219.comparison_id == "ab-test_219"
        arm2 = next(a for a in ab219.arms if a.arm_id == "arm_02")
        assert arm2.delivery_ids == ["delivery_540", "delivery_541"]
        assert len(arm2.norm_assignment_methods) == 2
        assert len(arm2.per_delivery_metadata) == 2
        assert "refill delivery" in arm2.norm_assignment_method.lower()
        assert any("refill delivery" in m.lower() for m in arm2.norm_assignment_methods)

        peers = repo.get_peer_scopes("campaign_02")
        assert len(peers) == 4
        assert all(p.case_id is None and p.eligible is None for p in peers)

        sample_out = repo.get_sample_output("case_01")
        assert sample_out is not None
        assert sample_out["case_id"] == "case_01"
        assert len(sample_out["allocations"]) == 2
        assert repo.get_sample_output("case_does_not_exist") is None


def test_pandas_loader_empty_frames_nullable_eligible_and_auto_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    settings = get_settings()
    loader = PandasAnalyticsLoader(db_path=settings.normalized_db_path)

    for df in (
        loader.load_deliveries(scope_ids=[]),
        loader.load_outcome_reports([]),
        loader.load_secondary_reports([]),
        loader.load_ad_limits([]),
    ):
        assert df.empty
        assert len(df.columns) > 0

    # Verify eligible=NULL in DB does not become True via bool(np.nan)
    synth_db = tmp_path / "synth.sqlite"
    conn = sqlite3.connect(synth_db)
    conn.executescript(
        """
        CREATE TABLE case_scopes (
            scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, raw_region TEXT,
            norm_region TEXT, raw_audience TEXT, norm_audience TEXT, platform TEXT,
            channel TEXT, device TEXT, os TEXT, raw_language TEXT, norm_language TEXT,
            raw_age_band TEXT, norm_age_band TEXT, eligible INTEGER, max_spend_usd TEXT
        );
        CREATE TABLE ads (
            ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_source TEXT, raw_brand TEXT,
            norm_brand TEXT, raw_ad_copy TEXT, norm_ad_copy TEXT, has_ad_copy INTEGER,
            raw_cta TEXT, norm_cta TEXT, has_cta INTEGER, raw_media_path TEXT,
            media_status TEXT, is_carousel INTEGER
        );
        CREATE TABLE deliveries (
            delivery_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, delivery_date TEXT,
            impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER,
            spend_usd TEXT
        );
        INSERT INTO case_scopes VALUES ('s1', 'case_x', 'US', 'NYC', 'NYC', 'All', 'All', 'Meta', 'Feed', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        INSERT INTO ads VALUES ('a1', 'c1', 'peer', 'Brand', 'Brand', NULL, NULL, 0, NULL, NULL, 0, '', 'empty_text_only', 0);
        INSERT INTO deliveries VALUES ('d1', 's1', 'a1', '2026-01-01', 100, 10, NULL, NULL, '12.50');
        """
    )
    conn.commit()
    conn.close()

    synth_loader = PandasAnalyticsLoader(db_path=synth_db)
    summary = synth_loader.summarize_case_deliveries("case_x")
    assert len(summary) == 1
    assert summary["eligible"].iloc[0] is None

    # Verify auto_sync=True invokes sync_dataset even when normalized.sqlite exists
    import src.data.quality_report as qr_mod
    import src.data.pandas_loader as pl_mod

    calls: list[str] = []

    def _fake_sync(*, dataset_dir: Path, cache_dir: Path, force_rebuild: bool = False):
        calls.append(f"{dataset_dir}:{cache_dir}")
        return None

    monkeypatch.setattr(qr_mod, "sync_dataset", _fake_sync)
    monkeypatch.setattr(pl_mod, "sync_dataset", _fake_sync)
    build_data_quality_report(settings.cache_dir, auto_sync=True)
    PandasAnalyticsLoader(db_path=settings.normalized_db_path, auto_sync=True)
    assert len(calls) == 2


def test_resolve_secondary_reports_target_filter_statuses_and_operators():
    resolver = ReportVersionResolver()
    sample = [
        SecondaryMetric(
            report_id="secondary-report_1",
            delivery_id="delivery_1",
            metric="target_rate",
            numerator=2,
            denominator=50,
            window_days=7,
            reported_on="2026-01-10",
        ),
        SecondaryMetric(
            report_id="secondary-report_2",
            delivery_id="delivery_1",
            metric="non_target_rate",
            numerator=20,
            denominator=50,
            window_days=7,
            reported_on="2026-01-10",
        ),
        SecondaryMetric(
            report_id="secondary-report_3",
            delivery_id="delivery_2",
            metric="target_rate",
            numerator=None,
            denominator=None,
            window_days=7,
            reported_on="2026-01-10",
        ),
        SecondaryMetric(
            report_id="secondary-report_4",
            delivery_id="delivery_3",
            metric="target_rate",
            numerator=0,
            denominator=0,
            window_days=7,
            reported_on="2026-01-10",
        ),
    ]

    res_le = resolver.resolve_secondary_reports(
        sample,
        as_of="2026-01-15",
        target_metric="target_rate",
        operator="<=",
        limit_pct=Decimal("10"),
    )
    by_id = {r.report_id: r for r in res_le.selected}
    assert by_id["secondary-report_1"].status == "confirmed"
    assert by_id["secondary-report_1"].rate_pct == Decimal("4.00")
    assert by_id["secondary-report_1"].meets_limit is True
    assert by_id["secondary-report_2"].status == "confirmed"
    assert by_id["secondary-report_2"].rate_pct == Decimal("40.00")
    assert by_id["secondary-report_2"].meets_limit is None
    assert by_id["secondary-report_3"].status == "pending"
    assert by_id["secondary-report_3"].meets_limit is None
    assert by_id["secondary-report_4"].status == "unavailable"
    assert by_id["secondary-report_4"].meets_limit is None

    res_ge = resolver.resolve_secondary_reports(
        sample[:1],
        as_of="2026-01-15",
        target_metric="target_rate",
        operator=">=",
        limit_pct=Decimal("5"),
    )
    assert res_ge.selected[0].meets_limit is False

    with pytest.raises(ValueError):
        resolver.resolve_secondary_reports(
            sample,
            as_of="2026-01-15",
            target_metric="target_rate",
            operator="==",
            limit_pct=Decimal("10"),
        )

    # Integration check on case_76: target metric is evaluated, non-target stays meets_limit=None
    settings = get_settings()
    with SQLAlchemyRepository(db_path=settings.normalized_db_path) as repo:
        audit76 = resolver.audit_case(repo, "case_76")
    target_secs = [s for s in audit76.secondary.selected if s.metric == "approved_poster_share_of_qr_entries"]
    non_target_secs = [s for s in audit76.secondary.selected if s.metric != "approved_poster_share_of_qr_entries"]
    assert len(target_secs) > 0
    assert all(s.meets_limit is not None for s in target_secs)
    assert len(non_target_secs) > 0
    assert all(s.meets_limit is None for s in non_target_secs)
