"""Category 7: Multimodal Media, Video/Audio, OCR/ASR, VL Creative, and Correlation tools (18 tools)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, model_validator

from src.data.canonical_models import EvidenceRecord
from src.data.temporal_audit import ReportVersionResolver
from src.decision.validator import extract_forbidden_temporal_source_ids
from src.media import (
    CreativeCorrelationRecord,
    DISCLAIMER_TEXT,
    ImageAnalysisOutput,
    VideoStoryboardOutput,
    analyze_image_creative,
    analyze_video_creative,
    correlate_creative_with_performance,
    extract_video_frames_and_audio,
    load_and_prepare_image,
    resolve_safe_media_path,
    run_ocr_on_image,
    summarize_creative_correlations,
    transcribe_audio_file,
)
from src.tools.tool_registry import (
    ToolOutputBase,
    dedupe_source_ids,
    dump_models,
    load_case_package,
    open_repository,
    registered_tool,
    resolve_settings,
)


class DiscoverMediaAssetsInput(BaseModel):
    case_id: str | None = None
    campaign_id: str | None = None
    ad_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_selector(self) -> DiscoverMediaAssetsInput:
        if not any(
            v and v.strip() for v in (self.case_id, self.campaign_id, self.ad_id)
        ):
            raise ValueError("Provide 'case_id', 'campaign_id', or 'ad_id'.")
        return self


class DiscoverMediaAssetsOutput(ToolOutputBase):
    assets: list[dict[str, Any]] = Field(default_factory=list)
    text_only_ad_ids: list[str] = Field(default_factory=list)
    carousel_ad_ids: list[str] = Field(default_factory=list)


class LoadMediaMetadataInput(BaseModel):
    media_path: str | None = None
    ad_id: str | None = None
    case_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_target(self) -> LoadMediaMetadataInput:
        if not any(
            v and v.strip() for v in (self.media_path, self.ad_id, self.case_id)
        ):
            raise ValueError("Provide 'media_path', 'ad_id', or 'case_id'.")
        return self


class LoadMediaMetadataOutput(ToolOutputBase):
    metadata: list[dict[str, Any]] = Field(default_factory=list)


class InspectImageAssetInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str | None = None
    max_edge_px: int | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None


class InspectImageAssetOutput(ToolOutputBase):
    asset_path: str
    sha256: str
    original_width: int
    original_height: int
    width: int
    height: int
    was_resized: bool
    mime_type: str
    sharpness_laplacian_var: float | None = None
    mean_brightness: float | None = None
    notes: list[str] = Field(default_factory=list)


class InspectVideoAssetInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str | None = None
    max_frames: int | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None


class InspectVideoAssetOutput(ToolOutputBase):
    asset_path: str
    sha256: str
    duration_seconds: float
    fps: float
    total_frames: int
    width: int
    height: int
    has_audio_stream: bool
    audio_extraction_status: str
    sampled_frame_count: int
    frame_timestamps: list[float] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ExtractVideoFramesInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str | None = None
    max_frames: int | None = None
    max_edge_px: int | None = None
    persist_frames: bool = True
    dataset_dir: str | None = None
    cache_dir: str | None = None


class ExtractVideoFramesOutput(ToolOutputBase):
    asset_path: str
    duration_seconds: float
    fps: float
    total_frames: int
    frames: list[dict[str, Any]] = Field(default_factory=list)


class ExtractVideoAudioInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None


class ExtractVideoAudioOutput(ToolOutputBase):
    asset_path: str
    has_audio_stream: bool
    audio_extraction_status: str
    audio_wav_path: str | None = None
    duration_seconds: float
    notes: list[str] = Field(default_factory=list)


class ExtractVideoTranscriptInput(BaseModel):
    media_path: str | None = None
    audio_wav_path: str | None = None
    ad_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_media_or_audio(self) -> ExtractVideoTranscriptInput:
        if (not self.media_path or not self.media_path.strip()) and (
            not self.audio_wav_path or not self.audio_wav_path.strip()
        ):
            raise ValueError("Either 'media_path' or 'audio_wav_path' must be provided.")
        return self


class ExtractVideoTranscriptOutput(ToolOutputBase):
    transcript_status: str
    transcript: str | None = None
    model: str
    provider: str
    error: str | None = None


class RunOcrInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None


class RunOcrOutput(ToolOutputBase):
    ocr_status: str
    text_lines: list[str] = Field(default_factory=list)
    full_text: str = ""
    provider: str
    model: str | None = None
    confidences: list[float] = Field(default_factory=list)
    error: str | None = None


class AnalyzeVisualCreativeInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str = ""
    asset_id: str | None = None
    campaign_context: dict[str, Any] | str | None = None
    ad_metadata: dict[str, Any] | None = None
    run_ocr: bool = True
    use_cache: bool = True
    force_refresh: bool = False
    dataset_dir: str | None = None
    cache_dir: str | None = None


class AnalyzeVisualCreativeOutput(ToolOutputBase):
    analysis: dict[str, Any]


class AnalyzeVideoStoryboardInput(BaseModel):
    media_path: str = Field(min_length=1)
    ad_id: str = ""
    asset_id: str | None = None
    campaign_context: dict[str, Any] | str | None = None
    ad_metadata: dict[str, Any] | None = None
    run_ocr: bool = True
    run_asr: bool = True
    max_frames: int | None = None
    use_cache: bool = True
    force_refresh: bool = False
    dataset_dir: str | None = None
    cache_dir: str | None = None


class AnalyzeVideoStoryboardOutput(ToolOutputBase):
    storyboard_analysis: dict[str, Any]


class CreativeFacetInput(BaseModel):
    ad_id: str | None = None
    media_path: str | None = None
    creative_analysis: dict[str, Any] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_input(self) -> CreativeFacetInput:
        if self.creative_analysis is None and not (
            (self.media_path and self.media_path.strip()) or (self.ad_id and self.ad_id.strip())
        ):
            raise ValueError("Provide 'creative_analysis', 'media_path', or 'ad_id'.")
        return self


class AnalyzeCTAPlacementOutput(ToolOutputBase):
    ad_id: str | None = None
    catalog_cta: str | None = None
    cta_visible: bool
    cta_text: str | None = None
    cta_placement: str | None = None
    cta_timestamp_seconds: float | None = None
    cta_visibility_score: float | None = None
    findings: list[str] = Field(default_factory=list)


class AnalyzeBrandVisibilityOutput(ToolOutputBase):
    ad_id: str | None = None
    expected_brand: str | None = None
    brand_visible: bool
    logo_placement: str | None = None
    brand_visible_segments: list[str] = Field(default_factory=list)
    ocr_brand_match: bool = False
    findings: list[str] = Field(default_factory=list)


class AnalyzeProductVisibilityOutput(ToolOutputBase):
    ad_id: str | None = None
    product_visible: bool
    product_visibility_score: float | None = None
    main_subject: str | None = None
    visual_hierarchy: dict[str, Any] | None = None
    findings: list[str] = Field(default_factory=list)


class AnalyzeMessageClarityOutput(ToolOutputBase):
    ad_id: str | None = None
    message_clarity: float
    campaign_alignment: float
    headline: str | None = None
    offer_visibility: str | None = None
    ad_copy_present: bool = False
    ocr_lines: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class AnalyzeCreativeConsistencyInput(BaseModel):
    case_id: str | None = None
    ad_ids: list[str] | None = None
    creative_analyses: list[dict[str, Any]] = Field(default_factory=list)
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_sources(self) -> AnalyzeCreativeConsistencyInput:
        if not self.creative_analyses and not (self.case_id and self.case_id.strip()):
            raise ValueError("Provide 'creative_analyses' or 'case_id'.")
        return self


class AnalyzeCreativeConsistencyOutput(ToolOutputBase):
    consistent: bool
    consistency_score: float
    ad_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    discrepancies: list[str] = Field(default_factory=list)


class LoadVideoSegmentMetricsInput(BaseModel):
    case_id: str | None = None
    delivery_ids: list[str] | None = None
    apply_as_of: bool = True
    dataset_dir: str | None = None
    cache_dir: str | None = None

    @model_validator(mode="after")
    def _require_case_or_deliveries(self) -> LoadVideoSegmentMetricsInput:
        if (not self.case_id or not self.case_id.strip()) and not self.delivery_ids:
            raise ValueError("Provide 'case_id' or 'delivery_ids'.")
        return self


class LoadVideoSegmentMetricsOutput(ToolOutputBase):
    segments: list[dict[str, Any]] = Field(default_factory=list)
    excluded_segment_ids: list[str] = Field(default_factory=list)


class CorrelateCreativeFeaturesInput(BaseModel):
    case_id: str = Field(min_length=1)
    creative_analysis: dict[str, Any]
    confounding_factors: list[str] | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None


class CorrelateCreativeFeaturesOutput(ToolOutputBase):
    case_id: str
    correlation: dict[str, Any]
    disclaimer: str = DISCLAIMER_TEXT


class BuildCreativeEvidenceInput(BaseModel):
    case_id: str = Field(min_length=1)
    creative_analyses: list[dict[str, Any]] = Field(default_factory=list)
    correlations: list[dict[str, Any]] = Field(default_factory=list)
    dataset_dir: str | None = None
    cache_dir: str | None = None


class BuildCreativeEvidenceOutput(ToolOutputBase):
    case_id: str
    creative_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    evidence_records: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER_TEXT


def _parse_creative_model(data: dict[str, Any]) -> ImageAnalysisOutput | VideoStoryboardOutput:
    if data.get("asset_type") == "video" or "storyboard" in data:
        return VideoStoryboardOutput.model_validate(data)
    return ImageAnalysisOutput.model_validate(data)


def _resolve_creative_and_ad(
    params: CreativeFacetInput,
) -> tuple[ImageAnalysisOutput | VideoStoryboardOutput, dict[str, Any] | None]:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    ad_dict: dict[str, Any] | None = None
    ad_id = params.ad_id

    if ad_id:
        with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
            ad_obj = repo.get_ad(ad_id)
            ad_dict = ad_obj.model_dump(mode="json")

    if params.creative_analysis is not None:
        model = _parse_creative_model(params.creative_analysis)
        if not ad_id and model.ad_id:
            try:
                with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
                    ad_dict = repo.get_ad(model.ad_id).model_dump(mode="json")
            except KeyError:
                ad_dict = None
        return model, ad_dict

    target_path = params.media_path
    if not target_path and ad_dict and ad_dict.get("media_assets"):
        target_path = ad_dict["media_assets"][0]["norm_path"]
    if not target_path:
        raise ValueError("No media_path or creative_analysis available for ad.")

    resolved = resolve_safe_media_path(target_path, settings=cfg)
    if resolved.media_type == "video":
        return analyze_video_creative(resolved.norm_path, ad_id=ad_id or "", settings=cfg), ad_dict
    return analyze_image_creative(resolved.norm_path, ad_id=ad_id or "", settings=cfg), ad_dict


@registered_tool(
    name="discover_media_assets",
    category="media",
    description="Discover image, video, carousel, and text-only ad assets for a case, campaign, or ad.",
    input_schema=DiscoverMediaAssetsInput,
    output_schema=DiscoverMediaAssetsOutput,
)
def discover_media_assets(params: DiscoverMediaAssetsInput) -> DiscoverMediaAssetsOutput:
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        if params.ad_id:
            ads = [repo.get_ad(params.ad_id)]
        else:
            camp_id = params.campaign_id
            if not camp_id and params.case_id:
                camp_id = repo.get_request(params.case_id).campaign_id
            assert camp_id
            ads = repo.get_campaign_ads(camp_id)

    assets: list[dict[str, Any]] = []
    text_only: list[str] = []
    carousels: list[str] = []
    for ad in ads:
        if ad.is_carousel:
            carousels.append(ad.ad_id)
        if not ad.media_assets:
            text_only.append(ad.ad_id)
        for m in ad.media_assets:
            assets.append({"ad_id": ad.ad_id, "ad_source": ad.ad_source, **m.model_dump(mode="json")})

    return DiscoverMediaAssetsOutput(
        assets=assets,
        text_only_ad_ids=text_only,
        carousel_ad_ids=carousels,
        source_ids=dedupe_source_ids(params.case_id, params.campaign_id, [a.ad_id for a in ads]),
    )


@registered_tool(
    name="load_media_metadata",
    category="media",
    description="Validate media containment inside dataset/media/ and load SHA-256, size, and media_type metadata.",
    input_schema=LoadMediaMetadataInput,
    output_schema=LoadMediaMetadataOutput,
)
def load_media_metadata(params: LoadMediaMetadataInput) -> LoadMediaMetadataOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    items: list[tuple[str | None, str]] = []
    if params.media_path:
        items.append((params.ad_id, params.media_path))
    else:
        with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
            if params.ad_id:
                ads = [repo.get_ad(params.ad_id)]
            else:
                assert params.case_id
                camp_id = repo.get_request(params.case_id).campaign_id
                ads = repo.get_campaign_ads(camp_id)
        for ad in ads:
            for m in ad.media_assets:
                items.append((ad.ad_id, m.norm_path))

    meta: list[dict[str, Any]] = []
    for aid, path_str in items:
        res = resolve_safe_media_path(path_str, settings=cfg)
        meta.append(
            {
                "ad_id": aid,
                "raw_path": res.raw_path,
                "norm_path": res.norm_path,
                "media_type": res.media_type,
                "file_size_bytes": res.file_size_bytes,
                "sha256": res.sha256,
            }
        )
    return LoadMediaMetadataOutput(
        metadata=meta,
        source_ids=dedupe_source_ids(
            params.case_id,
            params.ad_id,
            [m["ad_id"] for m in meta if m.get("ad_id")],
            [m["norm_path"] for m in meta],
        ),
    )


@registered_tool(
    name="inspect_image_asset",
    category="media",
    description="Safely load an image asset, flatten alpha, resize within max_image_edge_px, and measure sharpness/brightness.",
    input_schema=InspectImageAssetInput,
    output_schema=InspectImageAssetOutput,
)
def inspect_image_asset(params: InspectImageAssetInput) -> InspectImageAssetOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    prep = load_and_prepare_image(params.media_path, settings=cfg, max_edge_px=params.max_edge_px)
    return InspectImageAssetOutput(
        asset_path=prep.asset_path,
        sha256=prep.sha256,
        original_width=prep.original_width,
        original_height=prep.original_height,
        width=prep.width,
        height=prep.height,
        was_resized=prep.was_resized,
        mime_type=prep.mime_type,
        sharpness_laplacian_var=prep.sharpness_laplacian_var,
        mean_brightness=prep.mean_brightness,
        notes=list(prep.notes),
        source_ids=dedupe_source_ids(params.ad_id, prep.asset_path),
    )


@registered_tool(
    name="inspect_video_asset",
    category="media",
    description="Probe video stream duration, fps, resolution, frame count, and audio stream presence.",
    input_schema=InspectVideoAssetInput,
    output_schema=InspectVideoAssetOutput,
)
def inspect_video_asset(params: InspectVideoAssetInput) -> InspectVideoAssetOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    ext = extract_video_frames_and_audio(
        params.media_path, settings=cfg, max_frames=params.max_frames, persist_frames=False
    )
    return InspectVideoAssetOutput(
        asset_path=ext.asset_path,
        sha256=ext.sha256,
        duration_seconds=ext.duration_seconds,
        fps=ext.fps,
        total_frames=ext.total_frames,
        width=ext.width,
        height=ext.height,
        has_audio_stream=ext.has_audio_stream,
        audio_extraction_status=ext.audio_extraction_status,
        sampled_frame_count=len(ext.frames),
        frame_timestamps=[f.timestamp_seconds for f in ext.frames],
        notes=list(ext.notes),
        source_ids=dedupe_source_ids(params.ad_id, ext.asset_path),
    )


@registered_tool(
    name="extract_video_frames",
    category="media",
    description="Extract <= max_video_frames scene-change + uniform keyframes with timestamps and labels.",
    input_schema=ExtractVideoFramesInput,
    output_schema=ExtractVideoFramesOutput,
)
def extract_video_frames(params: ExtractVideoFramesInput) -> ExtractVideoFramesOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    ext = extract_video_frames_and_audio(
        params.media_path,
        settings=cfg,
        max_frames=params.max_frames,
        max_edge_px=params.max_edge_px,
        persist_frames=params.persist_frames,
    )
    frame_dicts = [
        {
            "frame_index": f.frame_index,
            "timestamp_seconds": f.timestamp_seconds,
            "timestamp_label": f.timestamp_label,
            "selection_reason": f.selection_reason,
            "scene_diff_score": f.scene_diff_score,
            "width": f.width,
            "height": f.height,
            "image_path": str(f.image_path) if f.image_path else None,
        }
        for f in ext.frames
    ]
    return ExtractVideoFramesOutput(
        asset_path=ext.asset_path,
        duration_seconds=ext.duration_seconds,
        fps=ext.fps,
        total_frames=ext.total_frames,
        frames=frame_dicts,
        source_ids=dedupe_source_ids(params.ad_id, ext.asset_path),
    )


@registered_tool(
    name="extract_video_audio",
    category="media",
    description="Detect and extract mono 16kHz PCM WAV audio from a video asset via FFmpeg.",
    input_schema=ExtractVideoAudioInput,
    output_schema=ExtractVideoAudioOutput,
)
def extract_video_audio(params: ExtractVideoAudioInput) -> ExtractVideoAudioOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    ext = extract_video_frames_and_audio(
        params.media_path, settings=cfg, max_frames=1, persist_frames=False
    )
    return ExtractVideoAudioOutput(
        asset_path=ext.asset_path,
        has_audio_stream=ext.has_audio_stream,
        audio_extraction_status=ext.audio_extraction_status,
        audio_wav_path=str(ext.audio_wav_path) if ext.audio_wav_path else None,
        duration_seconds=ext.duration_seconds,
        notes=list(ext.notes),
        source_ids=dedupe_source_ids(params.ad_id, ext.asset_path),
    )


@registered_tool(
    name="extract_video_transcript",
    category="media",
    description="Transcribe extracted video audio via NVIDIA Parakeet ASR, grading cleanly when audio is absent or unavailable.",
    input_schema=ExtractVideoTranscriptInput,
    output_schema=ExtractVideoTranscriptOutput,
)
def extract_video_transcript(params: ExtractVideoTranscriptInput) -> ExtractVideoTranscriptOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    wav_path = params.audio_wav_path
    src_ref = params.media_path or params.audio_wav_path
    if params.media_path:
        ext = extract_video_frames_and_audio(
            params.media_path, settings=cfg, max_frames=1, persist_frames=False
        )
        src_ref = ext.asset_path
        if not ext.has_audio_stream or ext.audio_wav_path is None:
            status = (
                "no_audio_stream"
                if ext.audio_extraction_status == "no_audio_stream"
                else "audio_transcript_unavailable"
            )
            return ExtractVideoTranscriptOutput(
                transcript_status=status,
                transcript=None,
                model=cfg.nvidia_asr_model,
                provider="none",
                error="; ".join(ext.notes) if ext.notes else None,
                source_ids=dedupe_source_ids(params.ad_id, src_ref),
                warnings=list(ext.notes),
            )
        wav_path = str(ext.audio_wav_path)

    asr = transcribe_audio_file(wav_path, settings=cfg)
    return ExtractVideoTranscriptOutput(
        transcript_status=asr.transcript_status,
        transcript=asr.transcript,
        model=asr.model,
        provider=asr.provider,
        error=asr.error,
        source_ids=dedupe_source_ids(params.ad_id, src_ref),
        warnings=list(asr.warnings),
    )


@registered_tool(
    name="run_ocr",
    category="media",
    description="Run NVIDIA OCR (nemotron-ocr-v2 -> paddleocr -> optional tesseract) on an image asset.",
    input_schema=RunOcrInput,
    output_schema=RunOcrOutput,
)
def run_ocr(params: RunOcrInput) -> RunOcrOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    res = run_ocr_on_image(params.media_path, settings=cfg)
    return RunOcrOutput(
        ocr_status=res.ocr_status,
        text_lines=list(res.text_lines),
        full_text=res.full_text,
        provider=res.provider,
        model=res.model,
        confidences=list(res.confidences),
        error=res.error,
        source_ids=dedupe_source_ids(params.ad_id, params.media_path),
        warnings=list(res.warnings),
    )


@registered_tool(
    name="analyze_visual_creative",
    category="media",
    description="Analyze an image creative using OCR + Nemotron 3.5 Super VL with SHA-256 disk caching.",
    input_schema=AnalyzeVisualCreativeInput,
    output_schema=AnalyzeVisualCreativeOutput,
)
def analyze_visual_creative(
    params: AnalyzeVisualCreativeInput,
) -> AnalyzeVisualCreativeOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    out = analyze_image_creative(
        params.media_path,
        asset_id=params.asset_id,
        ad_id=params.ad_id,
        campaign_context=params.campaign_context,
        ad_metadata=params.ad_metadata,
        settings=cfg,
        run_ocr=params.run_ocr,
        use_cache=params.use_cache,
        force_refresh=params.force_refresh,
    )
    return AnalyzeVisualCreativeOutput(
        analysis=out.model_dump(mode="json"),
        source_ids=dedupe_source_ids(out.ad_id, out.asset_path, out.asset_id),
    )


@registered_tool(
    name="analyze_video_storyboard",
    category="media",
    description="Analyze a video creative via sampled keyframes, OCR overlays, Parakeet ASR, and Nemotron 3.5 Super VL.",
    input_schema=AnalyzeVideoStoryboardInput,
    output_schema=AnalyzeVideoStoryboardOutput,
)
def analyze_video_storyboard(
    params: AnalyzeVideoStoryboardInput,
) -> AnalyzeVideoStoryboardOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    out = analyze_video_creative(
        params.media_path,
        asset_id=params.asset_id,
        ad_id=params.ad_id,
        campaign_context=params.campaign_context,
        ad_metadata=params.ad_metadata,
        settings=cfg,
        run_ocr=params.run_ocr,
        run_asr=params.run_asr,
        max_frames=params.max_frames,
        use_cache=params.use_cache,
        force_refresh=params.force_refresh,
    )
    return AnalyzeVideoStoryboardOutput(
        storyboard_analysis=out.model_dump(mode="json"),
        source_ids=dedupe_source_ids(out.ad_id, out.asset_path, out.asset_id),
    )


@registered_tool(
    name="analyze_cta_placement",
    category="media",
    description="Evaluate CTA visibility, placement/timestamp, and consistency with the ad catalog CTA.",
    input_schema=CreativeFacetInput,
    output_schema=AnalyzeCTAPlacementOutput,
)
def analyze_cta_placement(params: CreativeFacetInput) -> AnalyzeCTAPlacementOutput:
    model, ad_dict = _resolve_creative_and_ad(params)
    catalog_cta = ad_dict.get("norm_cta") if ad_dict else None
    findings: list[str] = []

    if isinstance(model, ImageAnalysisOutput):
        cta_vis = model.cta.visible
        cta_txt = model.cta.text
        cta_place = model.cta.placement
        cta_ts = None
        cta_score = 1.0 if cta_vis else 0.0
    else:
        cta_vis = model.cta_visibility >= 0.5
        cta_txt = next((s.text_overlay for s in model.storyboard if s.text_overlay), None)
        cta_place = "video_timeline"
        cta_ts = model.cta_timestamp_seconds
        cta_score = model.cta_visibility

    if not cta_vis:
        findings.append("Visual CTA is missing or low-prominence in creative.")
    if catalog_cta and cta_txt and catalog_cta.lower() != cta_txt.lower():
        findings.append(f"Catalog CTA ({catalog_cta!r}) differs from visual CTA ({cta_txt!r}).")

    return AnalyzeCTAPlacementOutput(
        ad_id=model.ad_id or params.ad_id,
        catalog_cta=catalog_cta,
        cta_visible=cta_vis,
        cta_text=cta_txt,
        cta_placement=cta_place,
        cta_timestamp_seconds=cta_ts,
        cta_visibility_score=cta_score,
        findings=findings,
        source_ids=dedupe_source_ids(model.ad_id or params.ad_id, model.asset_path, model.asset_id),
    )


@registered_tool(
    name="analyze_brand_visibility",
    category="media",
    description="Evaluate brand/logo visibility, placement, storyboard presence, and OCR brand mention.",
    input_schema=CreativeFacetInput,
    output_schema=AnalyzeBrandVisibilityOutput,
)
def analyze_brand_visibility(params: CreativeFacetInput) -> AnalyzeBrandVisibilityOutput:
    model, ad_dict = _resolve_creative_and_ad(params)
    expected_brand = ad_dict.get("norm_brand") if ad_dict else None

    if isinstance(model, ImageAnalysisOutput):
        brand_vis = model.brand_visible
        logo_place = model.logo_placement
        vis_segs: list[str] = []
        ocr_lines = model.ocr_text
    else:
        vis_segs = [f"{s.start_seconds}-{s.end_seconds}s:{s.scene}" for s in model.storyboard if s.brand_visible]
        brand_vis = len(vis_segs) > 0
        logo_place = None
        ocr_lines = model.ocr_overlays

    ocr_match = bool(
        expected_brand and any(expected_brand.lower() in ln.lower() for ln in ocr_lines)
    )
    findings: list[str] = []
    if not brand_vis:
        findings.append("Brand identity is not clearly visible in creative frames.")
    return AnalyzeBrandVisibilityOutput(
        ad_id=model.ad_id or params.ad_id,
        expected_brand=expected_brand,
        brand_visible=brand_vis,
        logo_placement=logo_place,
        brand_visible_segments=vis_segs,
        ocr_brand_match=ocr_match,
        findings=findings,
        source_ids=dedupe_source_ids(model.ad_id or params.ad_id, model.asset_path, model.asset_id),
    )


@registered_tool(
    name="analyze_product_visibility",
    category="media",
    description="Evaluate product visibility, focal subject, and visual hierarchy in creative assets.",
    input_schema=CreativeFacetInput,
    output_schema=AnalyzeProductVisibilityOutput,
)
def analyze_product_visibility(params: CreativeFacetInput) -> AnalyzeProductVisibilityOutput:
    model, _ = _resolve_creative_and_ad(params)
    if isinstance(model, ImageAnalysisOutput):
        prod_vis = model.product_visible
        prod_score = 1.0 if prod_vis else 0.0
        subj = model.main_subject
        hierarchy = model.visual_hierarchy.model_dump(mode="json")
    else:
        prod_score = model.product_visibility
        prod_vis = prod_score >= 0.5
        subj = model.opening_hook or (model.storyboard[0].scene if model.storyboard else None)
        hierarchy = None

    findings = [] if prod_vis else ["Product is absent or visually secondary in creative."]
    return AnalyzeProductVisibilityOutput(
        ad_id=model.ad_id or params.ad_id,
        product_visible=prod_vis,
        product_visibility_score=prod_score,
        main_subject=subj,
        visual_hierarchy=hierarchy,
        findings=findings,
        source_ids=dedupe_source_ids(model.ad_id or params.ad_id, model.asset_path, model.asset_id),
    )


@registered_tool(
    name="analyze_message_clarity",
    category="media",
    description="Evaluate message clarity, campaign alignment, headline/offer visibility, and copy/OCR synergy.",
    input_schema=CreativeFacetInput,
    output_schema=AnalyzeMessageClarityOutput,
)
def analyze_message_clarity(params: CreativeFacetInput) -> AnalyzeMessageClarityOutput:
    model, ad_dict = _resolve_creative_and_ad(params)
    ad_copy_present = bool(ad_dict.get("has_ad_copy")) if ad_dict else False

    if isinstance(model, ImageAnalysisOutput):
        clarity = model.message_clarity
        align = model.campaign_alignment
        headline = model.headline
        offer = model.offer_visibility
        ocr_lines = list(model.ocr_text)
        findings = list(model.weaknesses)
    else:
        clarity = model.message_clarity
        align = model.campaign_alignment
        headline = model.opening_hook
        offer = None
        ocr_lines = list(model.ocr_overlays)
        findings = list(model.creative_weaknesses)

    return AnalyzeMessageClarityOutput(
        ad_id=model.ad_id or params.ad_id,
        message_clarity=clarity,
        campaign_alignment=align,
        headline=headline,
        offer_visibility=offer,
        ad_copy_present=ad_copy_present,
        ocr_lines=ocr_lines,
        findings=findings,
        source_ids=dedupe_source_ids(model.ad_id or params.ad_id, model.asset_path, model.asset_id),
    )


def _load_cached_creative_analyses(
    *,
    creative_cache_dir: Any,
    ad_ids: set[str],
) -> list[ImageAnalysisOutput | VideoStoryboardOutput]:
    """Load cached creative analyses matching ad_ids from creative_cache_dir."""
    if not creative_cache_dir.is_dir():
        return []
    loaded: list[ImageAnalysisOutput | VideoStoryboardOutput] = []
    seen_keys: set[tuple[str, str]] = set()
    for cache_file in sorted(creative_cache_dir.glob("*.json")):
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            result = raw.get("result")
            if not isinstance(result, dict):
                continue
            model = _parse_creative_model(result)
        except Exception:
            continue
        if ad_ids and model.ad_id not in ad_ids:
            continue
        dedup_key = (model.ad_id, model.asset_sha256 or model.asset_id)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        loaded.append(model)
    return loaded


@registered_tool(
    name="analyze_creative_consistency",
    category="media",
    description="Check brand, CTA, copy, and alignment consistency across multiple creative analyses and ad catalog records.",
    input_schema=AnalyzeCreativeConsistencyInput,
    output_schema=AnalyzeCreativeConsistencyOutput,
)
def analyze_creative_consistency(
    params: AnalyzeCreativeConsistencyInput,
) -> AnalyzeCreativeConsistencyOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    parsed = [_parse_creative_model(item) for item in params.creative_analyses]
    ad_map: dict[str, Any] = {}
    if params.case_id:
        pkg = load_case_package(
            params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
        )
        ad_map = {a.ad_id: a for a in pkg.campaign_ads}
        if not parsed:
            target_ad_ids = set(params.ad_ids) if params.ad_ids else set(ad_map.keys())
            parsed = _load_cached_creative_analyses(
                creative_cache_dir=cfg.creative_cache_dir,
                ad_ids=target_ad_ids,
            )

    if params.ad_ids:
        wanted = set(params.ad_ids)
        parsed = [m for m in parsed if m.ad_id in wanted]

    if not parsed:
        raise ValueError(
            f"No creative analyses provided or found in creative cache for case_id={params.case_id!r}."
        )

    discrepancies: list[str] = []
    comparisons: list[dict[str, Any]] = []
    align_scores: list[float] = []

    for m in parsed:
        ad_obj = ad_map.get(m.ad_id)
        align_scores.append(m.campaign_alignment)
        if isinstance(m, ImageAnalysisOutput):
            brand_ok = m.brand_visible
            cta_ok = m.cta.visible
        else:
            brand_ok = any(s.brand_visible for s in m.storyboard)
            cta_ok = m.cta_visibility >= 0.5
        if not brand_ok:
            discrepancies.append(f"{m.ad_id or m.asset_id}: brand not visible.")
        if ad_obj is not None and ad_obj.has_cta and not cta_ok:
            discrepancies.append(
                f"{m.ad_id}: catalog specifies CTA {ad_obj.norm_cta!r} but visual CTA visibility is low."
            )
        comparisons.append(
            {
                "ad_id": m.ad_id,
                "asset_id": m.asset_id,
                "campaign_alignment": m.campaign_alignment,
                "message_clarity": m.message_clarity,
                "brand_visible": brand_ok,
                "cta_visible": cta_ok,
            }
        )

    avg_score = round(sum(align_scores) / len(align_scores), 3)
    return AnalyzeCreativeConsistencyOutput(
        consistent=len(discrepancies) == 0,
        consistency_score=avg_score,
        ad_comparisons=comparisons,
        discrepancies=discrepancies,
        source_ids=dedupe_source_ids(
            params.case_id, [m.ad_id for m in parsed if m.ad_id], [m.asset_path for m in parsed]
        ),
    )


@registered_tool(
    name="load_video_segment_metrics",
    category="media",
    description="Load timestamped video playback retention and CTA click segment metrics with as_of cutoff filtering.",
    input_schema=LoadVideoSegmentMetricsInput,
    output_schema=LoadVideoSegmentMetricsOutput,
)
def load_video_segment_metrics(
    params: LoadVideoSegmentMetricsInput,
) -> LoadVideoSegmentMetricsOutput:
    if params.case_id and params.apply_as_of:
        pkg = load_case_package(
            params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
        )
        segs = [
            seg.model_dump(mode="json")
            for d in pkg.deliveries
            for seg in d.video_segments
            if not params.delivery_ids or d.delivery_id in params.delivery_ids
        ]
        excluded = [
            ev.source_id
            for ev in pkg.audit_trail
            if ev.code == "future_video_segment_excluded" and ev.source_id
        ]
        return LoadVideoSegmentMetricsOutput(
            segments=segs,
            excluded_segment_ids=dedupe_source_ids(excluded),
            source_ids=dedupe_source_ids(
                pkg.case_id, [s["segment_report_id"] for s in segs]
            ),
        )

    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        if params.delivery_ids:
            dids = list(params.delivery_ids)
        else:
            assert params.case_id
            dids = [d.delivery_id for d in repo.get_deliveries_for_case(params.case_id)]
        raw_segs = repo.get_video_segment_metrics(dids)
        excluded_ids: list[str] = []
        if params.case_id and params.apply_as_of:
            cutoff = repo.get_request(params.case_id).as_of
            kept = [s for s in raw_segs if s.reported_on <= cutoff]
            excluded_ids = [s.segment_report_id for s in raw_segs if s.reported_on > cutoff]
            raw_segs = kept
    return LoadVideoSegmentMetricsOutput(
        segments=dump_models(raw_segs),
        excluded_segment_ids=excluded_ids,
        source_ids=dedupe_source_ids(
            params.case_id, [s.segment_report_id for s in raw_segs]
        ),
    )


@registered_tool(
    name="correlate_creative_features_with_performance",
    category="media",
    description="Link subjective VL creative observations to measured outcomes while blocking causal overclaiming.",
    input_schema=CorrelateCreativeFeaturesInput,
    output_schema=CorrelateCreativeFeaturesOutput,
)
def correlate_creative_features_with_performance(
    params: CorrelateCreativeFeaturesInput,
) -> CorrelateCreativeFeaturesOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    creative = _parse_creative_model(params.creative_analysis)
    all_deliveries = [*pkg.deliveries, *pkg.peer_deliveries]
    corr = correlate_creative_with_performance(
        creative,
        all_deliveries,
        primary_metric=pkg.request.objective,
        secondary_metric=pkg.request.secondary_metric,
        success_event=pkg.request.success_event,
        as_of=pkg.as_of,
        ab_comparisons=pkg.ab_comparisons,
        confounding_factors=params.confounding_factors,
        outcome_value_usd=pkg.request.outcome_value_usd,
        incentive_cost_usd=pkg.request.incentive_cost_usd,
    )
    return CorrelateCreativeFeaturesOutput(
        case_id=pkg.case_id,
        correlation=corr.model_dump(mode="json"),
        disclaimer=DISCLAIMER_TEXT,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            corr.ad_id,
            corr.performance_evidence.get("delivery_ids", []),
            [s["segment_report_id"] for s in corr.video_segment_alignment if s.get("segment_report_id")],
        ),
        warnings=list(corr.confounding_notes),
    )


@registered_tool(
    name="build_creative_evidence",
    category="media",
    description="Assemble grounded creative_recommendations and EvidenceRecords from VL analyses, correlations, and video segments.",
    input_schema=BuildCreativeEvidenceInput,
    output_schema=BuildCreativeEvidenceOutput,
)
def build_creative_evidence(
    params: BuildCreativeEvidenceInput,
) -> BuildCreativeEvidenceOutput:
    pkg = load_case_package(
        params.case_id, dataset_dir=params.dataset_dir, cache_dir=params.cache_dir
    )
    with open_repository(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir) as repo:
        audit = ReportVersionResolver().audit_case(repo, params.case_id)
    forbidden_ids = extract_forbidden_temporal_source_ids(pkg)

    parsed_analyses = [_parse_creative_model(item) for item in params.creative_analyses]
    all_deliveries = [*pkg.deliveries, *pkg.peer_deliveries]

    corr_records = []
    if params.correlations:
        corr_records = [
            CreativeCorrelationRecord.model_validate(c) for c in params.correlations
        ]
    else:
        for analysis in parsed_analyses:
            corr_records.append(
                correlate_creative_with_performance(
                    analysis,
                    all_deliveries,
                    primary_metric=pkg.request.objective,
                    secondary_metric=pkg.request.secondary_metric,
                    success_event=pkg.request.success_event,
                    as_of=pkg.as_of,
                    ab_comparisons=pkg.ab_comparisons,
                    outcome_value_usd=pkg.request.outcome_value_usd,
                    incentive_cost_usd=pkg.request.incentive_cost_usd,
                )
            )

    creative_recs: list[dict[str, Any]] = []
    evidence_recs: list[EvidenceRecord] = []
    for corr in corr_records:
        if corr.ad_id in forbidden_ids:
            continue
        creative_recs.append(
            {
                "ad_variant_id": corr.ad_id,
                "source_id": corr.ad_id,
                "correlation_status": corr.correlation_status,
                "evidence_quality": corr.evidence_quality,
                "creative_features": corr.creative_features,
                "video_segment_alignment": corr.video_segment_alignment,
                "confounding_notes": corr.confounding_notes,
                "disclaimer": DISCLAIMER_TEXT,
            }
        )
        evidence_recs.append(
            EvidenceRecord(
                source_id=corr.ad_id or pkg.case_id,
                record_type="creative_analysis",
                detail=(
                    f"Creative observation for {corr.ad_id}: status={corr.correlation_status}, "
                    f"quality={corr.evidence_quality}. {DISCLAIMER_TEXT}"
                ),
                as_of_valid=True,
                included=True,
            )
        )

    for seg_del in pkg.deliveries:
        for seg in seg_del.video_segments:
            if seg.segment_report_id in forbidden_ids:
                continue
            evidence_recs.append(
                EvidenceRecord(
                    source_id=seg.segment_report_id,
                    record_type="video_segment",
                    detail=(
                        f"Video segment {seg.timestamp_label} ({seg_del.delivery_id}): "
                        f"retention={seg.retention_pct}%, cta_clicks={seg.cta_clicks}."
                    ),
                    reported_on=seg.reported_on,
                    as_of_valid=True,
                    included=True,
                )
            )

    summary = summarize_creative_correlations(corr_records)
    return BuildCreativeEvidenceOutput(
        case_id=pkg.case_id,
        creative_recommendations=creative_recs,
        evidence_records=dump_models(evidence_recs),
        summary=summary,
        disclaimer=DISCLAIMER_TEXT,
        source_ids=dedupe_source_ids(
            pkg.case_id,
            [r.source_id for r in evidence_recs],
            [a.source_id for a in audit.all_row_decisions if a.status == "included"][:10],
        ),
    )
