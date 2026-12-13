"""TDD tests for Task 3: multimodal media loading, video/audio extraction, OCR/ASR, VL cache, and correlation."""

from __future__ import annotations

import json
import subprocess
import wave
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image

from src.config import Settings, get_settings
from data_foundation.models import (
    ABComparisonRecord,
    ABTestArmSummary,
    AdCreativeRecord,
    DeliveryEvidenceRecord,
    OutcomeSnapshotRecord,
    SecondarySnapshotRecord,
)
from src.data.canonical_models import (
    Delivery,
    MediaAsset,
    OutcomeReport,
    SecondaryMetric,
    VideoSegmentMetric,
)
from src.llm import LLMResponse, TokenUsageLedger
from src.media import (
    CreativeCorrelationRecord,
    ImageAnalysisOutput,
    VideoStoryboardOutput,
    analyze_image_creative,
    analyze_video_creative,
    correlate_creative_with_performance,
    extract_video_frames_and_audio,
    load_and_prepare_image,
    run_ocr_on_image,
    summarize_creative_correlations,
    transcribe_audio_file,
)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base = get_settings()
    data = base.model_dump()
    data.update(
        {
            "cache_dir": tmp_path / ".data_cache",
            "creative_cache_dir": tmp_path / ".data_cache" / "creative_cache",
            "nvidia_api_key": "nvapi-test-media-key-12345",
            "tesseract_cmd": "",
            "llm_max_retries": 2,
            "max_video_frames": 8,
            "max_image_edge_px": 1280,
        }
    )
    data.update(overrides)
    return Settings(**data)


def _sample_image_payload() -> dict[str, Any]:
    return {
        "main_subject": "Person wearing open-ear wireless earbuds outdoors",
        "brand_visible": True,
        "product_visible": True,
        "headline": "Open-Ear Comfort",
        "cta": {"text": "Shop Now", "visible": True, "placement": "bottom_center"},
        "visual_hierarchy": {
            "primary_element": "Close-up of ear clip product in use",
            "secondary_element": "Headline overlay",
            "tertiary_element": "Brand logo in top corner",
        },
        "message_clarity": 0.85,
        "campaign_alignment": 0.8,
        "visual_quality": 0.9,
        "strengths": ["Clear product focus", "Legible CTA button"],
        "weaknesses": ["Small legal footnote"],
        "observations": ["Outdoor portrait composition with high contrast text"],
        "uncertainties": [],
        "confidence": 0.88,
        "logo_placement": "top_left",
        "offer_visibility": "none",
        "distractions": [],
    }


def _sample_video_payload() -> dict[str, Any]:
    return {
        "storyboard": [
            {
                "start_seconds": 0.0,
                "end_seconds": 3.0,
                "scene": "Coffee counter morning rush",
                "visual_description": "Customer opens Starbucks app on phone",
                "text_overlay": "Skip the line",
                "brand_visible": True,
            },
            {
                "start_seconds": 3.0,
                "end_seconds": 7.0,
                "scene": "Order ahead phone demo",
                "visual_description": "Close-up of scheduled pickup selection in app",
                "text_overlay": "Order ahead",
                "brand_visible": True,
            },
            {
                "start_seconds": 7.0,
                "end_seconds": 10.0,
                "scene": "Pickup handoff and CTA",
                "visual_description": "Barista hands coffee cup to customer",
                "text_overlay": "Order now",
                "brand_visible": True,
            },
        ],
        "hook_strength": 0.78,
        "message_clarity": 0.86,
        "product_visibility": 0.84,
        "cta_visibility": 0.82,
        "cta_timestamp_seconds": 8.0,
        "campaign_alignment": 0.85,
        "creative_strengths": ["Demonstrates in-app scheduling clearly"],
        "creative_weaknesses": ["Product demo starts at 3s instead of opening frame"],
        "confidence": 0.87,
        "uncertainties": [],
    }


def test_pillow_image_loading_resizing_and_path_traversal_rejection(tmp_path: Path):
    settings = _make_settings(tmp_path, max_image_edge_px=1280)

    # Large real image (1080x1920) must downscale longest edge to <= 1280 while keeping aspect ratio
    large_rel = "media/anker-soundcore/aeroclip-open-ear-lifestyle-preview-1018299103893792.jpg"
    prepared_large = load_and_prepare_image(large_rel, settings=settings)
    assert prepared_large.original_width == 1080
    assert prepared_large.original_height == 1920
    assert prepared_large.was_resized is True
    assert max(prepared_large.width, prepared_large.height) == 1280
    assert prepared_large.width == 720
    assert prepared_large.height == 1280
    assert prepared_large.mime_type == "image/jpeg"
    assert prepared_large.base64_data_url.startswith("data:image/jpeg;base64,")
    assert len(prepared_large.sha256) == 64

    # Smaller real image (480x600) must NOT be upscaled
    small_asset = MediaAsset(
        ad_id="ad_test",
        carousel_index=0,
        raw_path="media/amul/nashik-scooping-parlour-1931441694681199.jpg",
        norm_path="media/amul/nashik-scooping-parlour-1931441694681199.jpg",
        media_type="image",
        path_safe=True,
        exists_on_disk=True,
    )
    prepared_small = load_and_prepare_image(small_asset, settings=settings)
    assert prepared_small.original_width == 480
    assert prepared_small.original_height == 600
    assert prepared_small.was_resized is False
    assert (prepared_small.width, prepared_small.height) == (480, 600)

    # Path traversal and outside-media containment must raise ValueError
    outside_file = tmp_path / "outside.jpg"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(outside_file)
    for bad_path in (
        "../problem_statement.md",
        "media/../../AGENTS.md",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "marketing_requests.csv",
        "campaign_briefs/01_starbucks.md",
        "media/bad\x00.jpg",
        outside_file,
    ):
        with pytest.raises(ValueError):
            load_and_prepare_image(bad_path, settings=settings)

    unsafe_asset = MediaAsset(
        ad_id="ad_evil",
        carousel_index=0,
        raw_path="../secret.jpg",
        norm_path="../secret.jpg",
        media_type="image",
        path_safe=False,
        exists_on_disk=False,
    )
    with pytest.raises(ValueError):
        load_and_prepare_image(unsafe_asset, settings=settings)


def test_opencv_and_ffmpeg_video_frame_and_audio_extraction(tmp_path: Path):
    settings = _make_settings(tmp_path, max_video_frames=8, max_image_edge_px=1280)
    video_rel = "media/starbucks/scheduled-pickup-1094349916323568.mp4"

    extracted = extract_video_frames_and_audio(video_rel, settings=settings)
    assert extracted.duration_seconds == pytest.approx(10.0, abs=0.25)
    assert 1 <= len(extracted.frames) <= settings.max_video_frames
    assert len(extracted.frames) == 8

    # First frame must be opening t=0, last frame near closing, timestamps strictly ascending
    assert extracted.frames[0].frame_index == 0
    assert extracted.frames[0].timestamp_seconds == pytest.approx(0.0, abs=0.05)
    assert extracted.frames[0].selection_reason == "opening"
    assert extracted.frames[-1].selection_reason == "closing"
    assert extracted.frames[-1].timestamp_seconds >= extracted.duration_seconds * 0.85
    timestamps = [f.timestamp_seconds for f in extracted.frames]
    assert timestamps == sorted(timestamps)
    assert len({f.frame_index for f in extracted.frames}) == len(extracted.frames)
    for frame in extracted.frames:
        assert max(frame.width, frame.height) <= settings.max_image_edge_px
        assert frame.base64_data_url.startswith("data:image/jpeg;base64,")

    # Audio track must be extracted via imageio-ffmpeg as 16kHz mono PCM WAV
    assert extracted.has_audio_stream is True
    assert extracted.audio_extraction_status == "extracted"
    assert extracted.audio_wav_path is not None
    assert extracted.audio_wav_path.is_file()
    with wave.open(str(extracted.audio_wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        assert wf.getnframes() > 0

    # Silent video (no audio stream) must succeed without error
    isolated_dataset = tmp_path / "isolated_ds"
    isolated_media = isolated_dataset / "media"
    isolated_media.mkdir(parents=True)
    silent_mp4 = isolated_media / "silent_sample.mp4"
    src_mp4 = settings.media_dir / "starbucks" / "scheduled-pickup-1094349916323568.mp4"
    proc = subprocess.run(
        [settings.ffmpeg_path, "-y", "-i", str(src_mp4), "-an", "-c:v", "copy", str(silent_mp4)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    silent_settings = _make_settings(
        tmp_path,
        dataset_dir=isolated_dataset,
        media_dir=isolated_media,
    )
    silent_extracted = extract_video_frames_and_audio("media/silent_sample.mp4", settings=silent_settings)
    assert silent_extracted.has_audio_stream is False
    assert silent_extracted.audio_wav_path is None
    assert silent_extracted.audio_extraction_status == "no_audio_stream"
    assert 1 <= len(silent_extracted.frames) <= silent_settings.max_video_frames


def test_media_pipeline_fallback_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1) OCR primary fails 404 -> fallback PaddleOCR succeeds
    calls: list[str] = []

    def ocr_fallback_transport(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "nemotron-ocr-v2" in str(request.url):
            return httpx.Response(404, json={"detail": "Not found"})
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "text_detections": [
                            {"text_prediction": {"text": "ORDER AHEAD", "confidence": 0.96}},
                            {"text_prediction": {"text": "SKIP THE LINE", "confidence": 0.91}},
                        ]
                    }
                ]
            },
        )

    settings = _make_settings(tmp_path)
    img = load_and_prepare_image(
        "media/amul/nashik-scooping-parlour-1931441694681199.jpg",
        settings=settings,
    )
    with httpx.Client(transport=httpx.MockTransport(ocr_fallback_transport)) as client:
        ocr_res = run_ocr_on_image(img, settings=settings, http_client=client)

    assert len(calls) == 2
    assert ocr_res.ocr_status == "ok"
    assert ocr_res.text_lines == ["ORDER AHEAD", "SKIP THE LINE"]
    assert "paddleocr" in ocr_res.provider

    # 2) All OCR endpoints fail + no tesseract binary -> graceful ocr_unavailable (never spawns pytesseract)
    import pytesseract

    tess_spy = MagicMock(side_effect=AssertionError("pytesseract must not be called when tesseract_cmd missing"))
    monkeypatch.setattr(pytesseract, "image_to_string", tess_spy)

    def all_fail_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(405, json={"detail": "Method not allowed"})

    no_tess_settings = _make_settings(tmp_path, tesseract_cmd="")
    with httpx.Client(transport=httpx.MockTransport(all_fail_transport)) as fail_client:
        degraded_ocr = run_ocr_on_image(img, settings=no_tess_settings, http_client=fail_client)
    assert degraded_ocr.ocr_status == "ocr_unavailable"
    assert degraded_ocr.text_lines == []

    # 3) ASR success + graceful audio_transcript_unavailable on 404/405/missing API key
    extracted = extract_video_frames_and_audio(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        settings=settings,
    )
    assert extracted.audio_wav_path is not None

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"text": "Order ahead with the Starbucks app."})
        )
    ) as asr_ok_client:
        asr_ok = transcribe_audio_file(extracted.audio_wav_path, settings=settings, http_client=asr_ok_client)
    assert asr_ok.transcript_status == "ok"
    assert asr_ok.transcript == "Order ahead with the Starbucks app."

    with httpx.Client(transport=httpx.MockTransport(all_fail_transport)) as asr_405_client:
        asr_405 = transcribe_audio_file(extracted.audio_wav_path, settings=settings, http_client=asr_405_client)
    assert asr_405.transcript_status == "audio_transcript_unavailable"
    assert asr_405.transcript is None

    no_key_settings = _make_settings(tmp_path, nvidia_api_key="")
    asr_nokey = transcribe_audio_file(extracted.audio_wav_path, settings=no_key_settings)
    assert asr_nokey.transcript_status == "audio_transcript_unavailable"
    assert asr_nokey.transcript is None

    # 4) Image VL analysis + SHA-256 creative cache hit skipping duplicate LLM calls
    mock_llm = MagicMock()
    mock_llm.vision_complete.return_value = LLMResponse(
        content=json.dumps(_sample_image_payload()),
        parsed_json=_sample_image_payload(),
        model=settings.nvidia_vision_model,
        prompt_tokens=300,
        completion_tokens=150,
        total_tokens=450,
    )

    with httpx.Client(transport=httpx.MockTransport(ocr_fallback_transport)) as ok_http:
        res1 = analyze_image_creative(
            "media/anker-soundcore/aeroclip-open-ear-lifestyle-preview-1018299103893792.jpg",
            asset_id="ad_img_1:media_0",
            ad_id="ad_img_1",
            campaign_context={"campaign_id": "campaign_01", "objective": "cost_per_outcome"},
            settings=settings,
            llm_client=mock_llm,
            http_client=ok_http,
        )
    assert isinstance(res1, ImageAnalysisOutput)
    assert res1.asset_type == "image"
    assert res1.ad_id == "ad_img_1"
    assert res1.ocr_status == "ok"
    assert res1.ocr_text == ["ORDER AHEAD", "SKIP THE LINE"]
    assert res1.cache_hit is False
    assert mock_llm.vision_complete.call_count == 1

    cache_files = list((settings.cache_dir / "creative_cache").glob("*.json"))
    assert len(cache_files) == 1

    # Second call with same asset/model/prompt MUST hit disk cache and skip LLM call
    res2 = analyze_image_creative(
        "media/anker-soundcore/aeroclip-open-ear-lifestyle-preview-1018299103893792.jpg",
        asset_id="ad_img_1:media_0",
        ad_id="ad_img_1",
        campaign_context={"campaign_id": "campaign_01", "objective": "cost_per_outcome"},
        settings=settings,
        llm_client=mock_llm,
    )
    assert res2.cache_hit is True
    assert res2.main_subject == res1.main_subject
    assert mock_llm.vision_complete.call_count == 1

    # 5) Video VL analysis with degraded ASR (404/405) + SHA-256 creative cache hit
    mock_video_llm = MagicMock()
    mock_video_llm.vision_complete.return_value = LLMResponse(
        content=json.dumps(_sample_video_payload()),
        parsed_json=_sample_video_payload(),
        model=settings.nvidia_vision_model,
        prompt_tokens=600,
        completion_tokens=250,
        total_tokens=850,
    )
    with httpx.Client(transport=httpx.MockTransport(all_fail_transport)) as degraded_http:
        vid1 = analyze_video_creative(
            "media/starbucks/scheduled-pickup-1094349916323568.mp4",
            asset_id="ad_13:media_0",
            ad_id="ad_13",
            campaign_context={"campaign_id": "campaign_01", "objective": "cost_per_outcome"},
            settings=settings,
            llm_client=mock_video_llm,
            http_client=degraded_http,
        )
    assert isinstance(vid1, VideoStoryboardOutput)
    assert vid1.asset_type == "video"
    assert vid1.transcript_status == "audio_transcript_unavailable"
    assert vid1.spoken_transcript is None
    assert vid1.ocr_status == "ocr_unavailable"
    assert vid1.cache_hit is False
    assert len(vid1.storyboard) == 3
    assert mock_video_llm.vision_complete.call_count == 1

    # Second call hits disk cache even without http/llm calls
    vid2 = analyze_video_creative(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        asset_id="ad_13:media_0",
        ad_id="ad_13",
        campaign_context={"campaign_id": "campaign_01", "objective": "cost_per_outcome"},
        settings=settings,
        llm_client=mock_video_llm,
    )
    assert vid2.cache_hit is True
    assert vid2.cta_timestamp_seconds == pytest.approx(8.0)
    assert mock_video_llm.vision_complete.call_count == 1


def test_creative_correlation_keeps_subjective_scores_distinct_from_measured_outcomes(tmp_path: Path):
    settings = _make_settings(tmp_path)
    video_output = VideoStoryboardOutput(
        asset_id="ad_13:media_0",
        ad_id="ad_13",
        asset_type="video",
        duration_seconds=10.0,
        storyboard=_sample_video_payload()["storyboard"],
        hook_strength=0.78,
        message_clarity=0.86,
        product_visibility=0.84,
        cta_visibility=0.82,
        cta_timestamp_seconds=8.0,
        campaign_alignment=0.85,
        creative_strengths=["Demonstrates in-app scheduling clearly"],
        creative_weaknesses=["Product demo starts at 3s instead of opening frame"],
        confidence=0.87,
        spoken_transcript=None,
        transcript_status="audio_transcript_unavailable",
        ocr_overlays=["Order ahead"],
        uncertainties=[],
        model_used=settings.nvidia_vision_model,
    )

    delivery = Delivery(
        delivery_id="delivery_03",
        scope_id="scope_01",
        ad_id="ad_13",
        delivery_date="2026-01-20",
        impressions=1500,
        clicks=64,
        video_starts=1180,
        spend_usd=Decimal("90.00"),
    )
    outcome = OutcomeReport(
        report_id="outcome_03",
        delivery_id="delivery_03",
        event="fulfilled_first_order",
        stage="outcome",
        count=15,
        reported_on="2026-01-29",
        status="confirmed",
    )
    secondary = SecondaryMetric(
        report_id="sec_03",
        delivery_id="delivery_03",
        metric="seven_day_uninstall_rate",
        numerator=3,
        denominator=25,
        window_days=7,
        reported_on="2026-01-29",
        rate_pct=Decimal("12.00"),
        status="confirmed",
        meets_limit=False,
    )
    segments = [
        VideoSegmentMetric(
            segment_report_id="video-segment_01",
            delivery_id="delivery_03",
            segment_start_ms=0,
            segment_end_ms=3000,
            playbacks_at_start=1180,
            playbacks_at_end=690,
            cta_clicks=14,
            reported_on="2026-01-29",
        ),
        VideoSegmentMetric(
            segment_report_id="video-segment_02",
            delivery_id="delivery_03",
            segment_start_ms=3000,
            segment_end_ms=4000,
            playbacks_at_start=690,
            playbacks_at_end=580,
            cta_clicks=36,
            reported_on="2026-01-29",
        ),
        # Future segment after as_of must be excluded
        VideoSegmentMetric(
            segment_report_id="video-segment_99",
            delivery_id="delivery_03",
            segment_start_ms=4000,
            segment_end_ms=7000,
            playbacks_at_start=580,
            playbacks_at_end=450,
            cta_clicks=5,
            reported_on="2026-02-15",
        ),
    ]

    record = correlate_creative_with_performance(
        creative_analysis=video_output,
        deliveries=[delivery],
        outcomes=[outcome],
        secondary_metrics=[secondary],
        video_segments=segments,
        primary_metric="cost_per_outcome",
        secondary_metric="seven_day_uninstall_rate",
        as_of="2026-01-30",
    )
    assert isinstance(record, CreativeCorrelationRecord)
    assert record.ad_id == "ad_13"
    assert record.correlation_status == "sufficient_data"
    assert record.evidence_quality == "resolved"
    assert record.disclaimer == "Creative scores are subjective model observations, not causal performance drivers."

    # Subjective scores stay in creative_features, measured outcomes in performance_evidence
    assert record.creative_features["message_clarity"] == pytest.approx(0.86)
    assert record.creative_features["feature_source"] == "subjective_multimodal_observation"
    assert "message_clarity" not in record.performance_evidence
    assert record.performance_evidence["delivery_count"] == 1
    assert record.performance_evidence["impressions"] == 1500
    assert record.performance_evidence["clicks"] == 64
    assert record.performance_evidence["conversions"] == 15
    assert record.performance_evidence["primary_metric"] == "cost_per_outcome"
    assert record.performance_evidence["primary_metric_value"] == pytest.approx(6.0)
    assert record.performance_evidence["secondary_metric"] == "seven_day_uninstall_rate"
    assert record.performance_evidence["secondary_metric_value"] == pytest.approx(12.0)

    # Video segment alignment excludes future segment and matches storyboard scenes
    assert len(record.video_segment_alignment) == 2
    seg2 = record.video_segment_alignment[1]
    assert seg2["segment_report_id"] == "video-segment_02"
    assert seg2["cta_clicks"] == 36
    assert "Order ahead phone demo" in seg2["matched_storyboard_scenes"]

    # Pending outcome + multiple scopes -> insufficient/confounded & never converts pending to 0
    pending_outcome = OutcomeReport(
        report_id="outcome_pending",
        delivery_id="delivery_03",
        event="fulfilled_first_order",
        stage="outcome",
        count=None,
        reported_on="2026-01-29",
        status="pending",
    )
    pending_record = correlate_creative_with_performance(
        creative_analysis=video_output,
        deliveries=[delivery],
        outcomes=[pending_outcome],
        secondary_metrics=[secondary],
        video_segments=segments,
        primary_metric="cost_per_outcome",
        secondary_metric="seven_day_uninstall_rate",
        as_of="2026-01-30",
    )
    assert pending_record.correlation_status == "insufficient_data"
    assert pending_record.evidence_quality == "partial"
    assert pending_record.performance_evidence["conversions"] is None

    # Multi-scope deliveries without controlled isolation -> confounded
    del_scope2 = Delivery(
        delivery_id="delivery_04",
        scope_id="scope_02",
        ad_id="ad_13",
        delivery_date="2026-01-21",
        impressions=1200,
        clicks=40,
        spend_usd=Decimal("70.00"),
    )
    outcome2 = OutcomeReport(
        report_id="outcome_04",
        delivery_id="delivery_04",
        event="fulfilled_first_order",
        stage="outcome",
        count=10,
        reported_on="2026-01-29",
        status="confirmed",
    )
    confounded_record = correlate_creative_with_performance(
        creative_analysis=video_output,
        deliveries=[delivery, del_scope2],
        outcomes=[outcome, outcome2],
        secondary_metrics=[secondary],
        video_segments=segments,
        primary_metric="cost_per_outcome",
        secondary_metric="seven_day_uninstall_rate",
        as_of="2026-01-30",
    )
    assert confounded_record.correlation_status == "confounded"
    assert any("scope" in note.lower() for note in confounded_record.confounding_notes)


def test_ocr_asr_retries_secret_redaction_and_optional_tesseract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    secret = "nvapi-secret-media-999999"
    settings = _make_settings(tmp_path, nvidia_api_key=secret, llm_max_retries=2)
    img = load_and_prepare_image(
        "media/amul/nashik-scooping-parlour-1931441694681199.jpg",
        settings=settings,
    )
    ledger = TokenUsageLedger()

    # Transient 429 retries and recovers cleanly without leaking secret
    attempts = {"ocr": 0}

    def retry_ocr_transport(request: httpx.Request) -> httpx.Response:
        attempts["ocr"] += 1
        if attempts["ocr"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": f"bad {secret}"})
        return httpx.Response(200, json={"data": [{"text": "Amul Ice Cream"}]})

    with httpx.Client(transport=httpx.MockTransport(retry_ocr_transport)) as client:
        res = run_ocr_on_image(
            img,
            settings=settings,
            http_client=client,
            ledger=ledger,
            request_id="case_ocr_1",
            sleep_fn=lambda _: None,
        )
    assert attempts["ocr"] == 2
    assert res.ocr_status == "ok"
    assert res.text_lines == ["Amul Ice Cream"]
    summary = ledger.get_summary()
    assert summary.by_model["nvidia/nemotron-ocr-v2"].successful_calls == 1

    # Secret must never appear in degraded OCR/ASR errors or warnings
    def leak_error_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text=f"Rejected Bearer {secret}")

    with httpx.Client(transport=httpx.MockTransport(leak_error_transport)) as err_client:
        err_ocr = run_ocr_on_image(img, settings=settings, http_client=err_client)
        assert err_ocr.ocr_status == "ocr_unavailable"
        assert secret not in (err_ocr.error or "")
        assert all(secret not in w for w in err_ocr.warnings)

        dummy_wav = tmp_path / "sample.wav"
        dummy_wav.write_bytes(b"RIFF" + b"\x00" * 100)
        err_asr = transcribe_audio_file(dummy_wav, settings=settings, http_client=err_client)
        assert err_asr.transcript_status == "audio_transcript_unavailable"
        assert secret not in (err_asr.error or "")
        assert all(secret not in w for w in err_asr.warnings)

    # Optional pytesseract only runs when tesseract_cmd exists on disk
    fake_tess_exe = tmp_path / "tesseract.exe"
    fake_tess_exe.write_text("stub", encoding="utf-8")
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_string", lambda _pil: "Line One\n  Line Two  ")
    tess_settings = _make_settings(
        tmp_path,
        nvidia_api_key="",
        tesseract_cmd=str(fake_tess_exe),
    )
    tess_res = run_ocr_on_image(img, settings=tess_settings)
    assert tess_res.ocr_status == "ok"
    assert tess_res.provider == "pytesseract"
    assert tess_res.text_lines == ["Line One", "Line Two"]


def test_video_extractor_edge_frame_caps_and_missing_ffmpeg(tmp_path: Path):
    no_ffmpeg_settings = _make_settings(tmp_path, ffmpeg_path="", max_video_frames=2)
    extracted_2 = extract_video_frames_and_audio(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        settings=no_ffmpeg_settings,
    )
    assert len(extracted_2.frames) == 2
    assert extracted_2.frames[0].selection_reason == "opening"
    assert extracted_2.frames[1].selection_reason == "closing"
    assert extracted_2.audio_extraction_status == "ffmpeg_unavailable"
    assert extracted_2.audio_wav_path is None

    extracted_1 = extract_video_frames_and_audio(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        settings=no_ffmpeg_settings,
        max_frames=1,
    )
    assert len(extracted_1.frames) == 1
    assert extracted_1.frames[0].frame_index == 0


def test_creative_cache_offline_hit_invalidation_and_think_json_recovery(tmp_path: Path):
    settings = _make_settings(tmp_path)
    raw_content = "<think>Evaluating composition...</think>\n```json\n" + json.dumps(
        _sample_image_payload()
    ) + "\n```"

    mock_llm = MagicMock()
    mock_llm.vision_complete.return_value = LLMResponse(
        content=raw_content,
        parsed_json=None,
        parsed_model=None,
        model=settings.nvidia_vision_model,
    )

    out1 = analyze_image_creative(
        "media/amul/parbhani-parlour-1705825387657865.jpg",
        ad_id="ad_amul_1",
        campaign_context={"campaign_id": "camp_amul", "objective": "net_value"},
        settings=settings,
        llm_client=mock_llm,
        run_ocr=False,
    )
    assert out1.cache_hit is False
    assert out1.main_subject == "Person wearing open-ear wireless earbuds outdoors"
    assert mock_llm.vision_complete.call_count == 1

    # Offline cache hit with NO API key and NO llm_client must succeed without MissingAPIKeyError
    offline_settings = _make_settings(tmp_path, nvidia_api_key="")
    out_offline = analyze_image_creative(
        "media/amul/parbhani-parlour-1705825387657865.jpg",
        ad_id="ad_amul_1",
        campaign_context={"campaign_id": "camp_amul", "objective": "net_value"},
        settings=offline_settings,
        llm_client=None,
    )
    assert out_offline.cache_hit is True
    assert out_offline.asset_sha256 == out1.asset_sha256

    # Changing campaign_context or model_id produces a new prompt_hash/model key -> cache miss
    other_ctx_out = analyze_image_creative(
        "media/amul/parbhani-parlour-1705825387657865.jpg",
        ad_id="ad_amul_1",
        campaign_context={"campaign_id": "camp_amul", "objective": "max_confirmed_outcomes"},
        settings=settings,
        llm_client=mock_llm,
        run_ocr=False,
    )
    assert other_ctx_out.cache_hit is False
    assert other_ctx_out.prompt_hash != out1.prompt_hash
    assert mock_llm.vision_complete.call_count == 2


def test_correlation_with_delivery_evidence_record_net_value_and_ab_confounders(tmp_path: Path):
    settings = _make_settings(tmp_path)
    img_output = ImageAnalysisOutput(
        asset_id="ad_25:media_0",
        ad_id="ad_25",
        asset_type="image",
        main_subject="Developer workstation graphic",
        brand_visible=True,
        product_visible=True,
        headline="Manage API Sprawl",
        cta={"text": "Download", "visible": True, "placement": "bottom_left"},
        visual_hierarchy={"primary_element": "Headline", "secondary_element": "CTA button"},
        message_clarity=0.9,
        campaign_alignment=0.88,
        visual_quality=0.85,
        confidence=0.9,
        model_used=settings.nvidia_vision_model,
    )
    ad_rec = AdCreativeRecord(
        ad_id="ad_25",
        campaign_id="campaign_05",
        ad_source="campaign",
        raw_brand="Postman",
        norm_brand="Postman",
        has_ad_copy=True,
        has_cta=True,
        raw_media_path="media/postman/api-platform-finserv-guide-4126846444292440.jpg",
        media_status="present",
        is_carousel=False,
    )
    del_ev = DeliveryEvidenceRecord(
        delivery_id="delivery_25",
        scope_id="scope_25",
        ad_id="ad_25",
        delivery_date="2026-01-20",
        impressions=2000,
        clicks=100,
        spend_usd=Decimal("50.00"),
        ad=ad_rec,
        target_outcome=OutcomeSnapshotRecord(
            report_id="out_25",
            delivery_id="delivery_25",
            event="qualified_download",
            stage="outcome",
            count=10,
            reported_on="2026-01-28",
            status="confirmed",
        ),
        target_secondary=SecondarySnapshotRecord(
            report_id="sec_25",
            delivery_id="delivery_25",
            metric="refund_rate",
            numerator=1,
            denominator=10,
            rate_pct=Decimal("10.00"),
            window_days=7,
            reported_on="2026-01-28",
            status="confirmed",
            meets_limit=True,
        ),
        video_segments=[],
    )
    ab_multi = ABComparisonRecord(
        comparison_id="ab_99",
        reported_on="2026-01-28",
        poolability_status="not_poolable",
        pooling_reason="assignment method mismatch",
        arms=[
            ABTestArmSummary(
                arm_id="arm_1",
                delivery_ids=["delivery_25"],
                ad_ids=["ad_25"],
                scope_ids=["scope_25"],
                poolability_status="not_poolable",
                raw_assignment_method="geo",
                norm_assignment_method="geo",
                raw_changed_element="headline and background image",
                norm_changed_element="headline and background image",
                raw_held_fixed="audience",
                norm_held_fixed="audience",
                outcome_status="confirmed",
                secondary_status="confirmed",
            )
        ],
    )

    corr = correlate_creative_with_performance(
        creative_analysis=img_output,
        deliveries=[del_ev],
        primary_metric="net_value",
        secondary_metric="refund_rate",
        ab_comparisons=[ab_multi],
        outcome_value_usd=Decimal("15.00"),
        incentive_cost_usd=Decimal("2.00"),
        as_of="2026-01-30",
    )
    # net_value = 10 * (15 - 2) - 50 = 80.0
    assert corr.performance_evidence["primary_metric_value"] == pytest.approx(80.0)
    assert corr.performance_evidence["secondary_metric_value"] == pytest.approx(10.0)
    assert corr.correlation_status == "confounded"
    assert corr.evidence_quality == "resolved"

    empty_corr = correlate_creative_with_performance(
        creative_analysis=img_output,
        deliveries=[],
        primary_metric="cost_per_outcome",
    )
    assert empty_corr.correlation_status == "insufficient_data"
    assert empty_corr.evidence_quality == "unresolved"
    assert empty_corr.performance_evidence["conversions"] is None

    summary = summarize_creative_correlations([corr, empty_corr])
    assert summary["total_ads"] == 2
    assert summary["confounded_ads"] == ["ad_25"]
    assert summary["insufficient_data_ads"] == ["ad_25"]


def test_correlation_regression_empty_deliveries_and_ab_scoping_as_of(tmp_path: Path):
    settings = _make_settings(tmp_path)
    video_output = VideoStoryboardOutput(
        asset_id="ad_13:media_0",
        ad_id="ad_13",
        asset_type="video",
        duration_seconds=10.0,
        storyboard=_sample_video_payload()["storyboard"],
        hook_strength=0.78,
        message_clarity=0.86,
        product_visibility=0.84,
        cta_visibility=0.82,
        cta_timestamp_seconds=8.0,
        campaign_alignment=0.85,
        creative_strengths=["Clear app demo"],
        creative_weaknesses=[],
        confidence=0.87,
        spoken_transcript="Order ahead",
        transcript_status="ok",
        ocr_overlays=["Order ahead"],
        uncertainties=[],
        model_used=settings.nvidia_vision_model,
    )

    # Regression 1: shared video_segments from another ad/delivery must NOT align when ad_13 has 0 deliveries at as_of
    future_delivery = Delivery(
        delivery_id="delivery_future",
        scope_id="scope_01",
        ad_id="ad_13",
        delivery_date="2026-02-10",
        impressions=1000,
        clicks=50,
        spend_usd=Decimal("50.00"),
    )
    unrelated_segment = VideoSegmentMetric(
        segment_report_id="video-segment_unrelated",
        delivery_id="delivery_other_ad",
        segment_start_ms=0,
        segment_end_ms=3000,
        playbacks_at_start=500,
        playbacks_at_end=350,
        cta_clicks=12,
        reported_on="2026-01-25",
    )
    zero_del_corr = correlate_creative_with_performance(
        creative_analysis=video_output,
        deliveries=[future_delivery],
        video_segments=[unrelated_segment],
        as_of="2026-01-30",
    )
    assert zero_del_corr.performance_evidence["delivery_count"] == 0
    assert zero_del_corr.video_segment_alignment == []

    # Regression 2: future-dated or unrelated ab_comparisons must NOT falsely confound target ad
    valid_delivery = Delivery(
        delivery_id="delivery_13",
        scope_id="scope_01",
        ad_id="ad_13",
        delivery_date="2026-01-20",
        impressions=1500,
        clicks=60,
        spend_usd=Decimal("60.00"),
    )
    valid_outcome = OutcomeReport(
        report_id="outcome_13",
        delivery_id="delivery_13",
        event="fulfilled_first_order",
        stage="outcome",
        count=12,
        reported_on="2026-01-29",
        status="confirmed",
    )
    future_ab_for_ad13 = ABComparisonRecord(
        comparison_id="ab_future_13",
        reported_on="2026-02-15",
        poolability_status="not_poolable",
        pooling_reason="future mismatch",
        arms=[
            ABTestArmSummary(
                arm_id="arm_f1",
                delivery_ids=["delivery_13"],
                ad_ids=["ad_13"],
                scope_ids=["scope_01"],
                poolability_status="not_poolable",
                raw_assignment_method="geo",
                norm_assignment_method="geo",
                raw_changed_element="opening scene and copy",
                norm_changed_element="opening scene and copy",
                raw_held_fixed="audience",
                norm_held_fixed="audience",
                outcome_status="confirmed",
                secondary_status="confirmed",
            )
        ],
    )
    unrelated_ab_in_cutoff = ABComparisonRecord(
        comparison_id="ab_unrelated_99",
        reported_on="2026-01-25",
        poolability_status="not_poolable",
        pooling_reason="unrelated delivery heterogeneity",
        arms=[
            ABTestArmSummary(
                arm_id="arm_u1",
                delivery_ids=["delivery_999"],
                ad_ids=["ad_999"],
                scope_ids=["scope_99"],
                poolability_status="not_poolable",
                raw_assignment_method="geo",
                norm_assignment_method="geo",
                raw_changed_element="headline and offer",
                norm_changed_element="headline and offer",
                raw_held_fixed="platform",
                norm_held_fixed="platform",
                outcome_status="confirmed",
                secondary_status="confirmed",
            )
        ],
    )

    clean_corr = correlate_creative_with_performance(
        creative_analysis=video_output,
        deliveries=[valid_delivery],
        outcomes=[valid_outcome],
        ab_comparisons=[future_ab_for_ad13, unrelated_ab_in_cutoff],
        as_of="2026-01-30",
    )
    assert clean_corr.correlation_status == "sufficient_data"
    assert not any("ab_future_13" in note for note in clean_corr.confounding_notes)
    assert not any("ab_unrelated_99" in note for note in clean_corr.confounding_notes)


def test_creative_cache_dir_override_and_video_options_in_prompt_hash(tmp_path: Path):
    custom_creative_cache = tmp_path / "custom_creative_cache_root"
    settings = _make_settings(tmp_path, creative_cache_dir=custom_creative_cache)

    mock_img_llm = MagicMock()
    mock_img_llm.vision_complete.return_value = LLMResponse(
        content=json.dumps(_sample_image_payload()),
        parsed_json=_sample_image_payload(),
        model=settings.nvidia_vision_model,
    )
    res_img = analyze_image_creative(
        "media/amul/nashik-scooping-parlour-1931441694681199.jpg",
        ad_id="ad_cache_override",
        settings=settings,
        llm_client=mock_img_llm,
        run_ocr=False,
    )
    assert res_img.cache_hit is False
    written_files = list(custom_creative_cache.glob("image_*.json"))
    assert len(written_files) == 1
    assert not (settings.cache_dir / "creative_cache").exists()

    # Video prompt_hash must change when max_frames, run_ocr, or run_asr changes
    mock_vid_llm = MagicMock()
    mock_vid_llm.vision_complete.return_value = LLMResponse(
        content=json.dumps(_sample_video_payload()),
        parsed_json=_sample_video_payload(),
        model=settings.nvidia_vision_model,
    )
    v1 = analyze_video_creative(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        ad_id="ad_vid_opts",
        settings=settings,
        llm_client=mock_vid_llm,
        run_ocr=False,
        run_asr=False,
        max_frames=8,
    )
    v2 = analyze_video_creative(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        ad_id="ad_vid_opts",
        settings=settings,
        llm_client=mock_vid_llm,
        run_ocr=False,
        run_asr=False,
        max_frames=4,
    )
    v3 = analyze_video_creative(
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        ad_id="ad_vid_opts",
        settings=settings,
        llm_client=mock_vid_llm,
        run_ocr=True,
        run_asr=False,
        max_frames=8,
    )
    assert v1.cache_hit is False
    assert v2.cache_hit is False
    assert v3.cache_hit is False
    assert len({v1.prompt_hash, v2.prompt_hash, v3.prompt_hash}) == 3
    assert mock_vid_llm.vision_complete.call_count == 3
