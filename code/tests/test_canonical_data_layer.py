"""TDD tests for Task 1: config, exact prompts, canonical models, SQLAlchemy/Pandas, temporal audit, and quality report."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import imageio_ffmpeg
import pytest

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
    assert [l.limit_id for l in lim_res.active] == ["ad-limit_138"]
    assert [l.limit_id for l in lim_res.upcoming] == ["ad-limit_139"]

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
