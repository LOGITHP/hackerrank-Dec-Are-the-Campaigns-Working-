"""Multimodal VL creative analyzer (Nemotron 3.5 Super VL) with SHA-256 disk caching."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping

import httpx
from pydantic import BaseModel, Field, model_validator

from data_foundation.models import MediaAssetRecord
from src.config import Settings, get_settings, load_prompt
from src.data.canonical_models import MediaAsset
from src.llm.llm_client import NVIDIANIMClient, TokenUsageLedger, extract_json_from_text
from src.media.asset_loader import (
    load_and_prepare_image,
    resolve_safe_media_path,
)
from src.media.ocr_and_asr import (
    AsrResult,
    OcrResult,
    run_ocr_on_image,
    transcribe_audio_file,
)
from src.media.video_processor import (
    ExtractedVideoMedia,
    extract_video_frames_and_audio,
)

logger = logging.getLogger(__name__)
_CACHE_MAP_LOCK = threading.Lock()
_CACHE_KEY_LOCKS: dict[str, threading.RLock] = {}


@contextmanager
def _asset_cache_guard(cache_file: Path):
    key = str(cache_file)
    with _CACHE_MAP_LOCK:
        lock = _CACHE_KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _CACHE_KEY_LOCKS[key] = lock
    with lock:
        yield

_CACHE_SCHEMA_VERSION = "v1"


class CreativeCTA(BaseModel):
    """Call-to-action visibility and placement extracted from an image creative."""

    text: str | None = None
    visible: bool = False
    placement: str | None = None


class VisualHierarchy(BaseModel):
    """Primary, secondary, and tertiary focal elements in an image creative."""

    primary_element: str
    secondary_element: str | None = None
    tertiary_element: str | None = None


class ImageAnalysisOutput(BaseModel):
    """Structured multimodal analysis of a single image creative asset."""

    asset_id: str
    ad_id: str
    asset_type: Literal["image"] = "image"
    main_subject: str
    brand_visible: bool
    product_visible: bool
    headline: str | None = None
    cta: CreativeCTA
    visual_hierarchy: VisualHierarchy
    message_clarity: float = Field(ge=0.0, le=1.0)
    campaign_alignment: float = Field(ge=0.0, le=1.0)
    visual_quality: float = Field(ge=0.0, le=1.0)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    ocr_text: list[str] = Field(default_factory=list)
    ocr_status: str = "ocr_unavailable"
    logo_placement: str | None = None
    offer_visibility: str | None = None
    distractions: list[str] = Field(default_factory=list)
    model_used: str
    asset_path: str = ""
    asset_sha256: str = ""
    prompt_hash: str = ""
    cache_hit: bool = False
    image_width: int | None = None
    image_height: int | None = None
    audience_relevance: str | float | None = None


class StoryboardSegment(BaseModel):
    """Timestamped video storyboard segment observation."""

    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    scene: str
    visual_description: str
    text_overlay: str | None = None
    brand_visible: bool = False


class VideoStoryboardOutput(BaseModel):
    """Structured multimodal storyboard & transcript analysis for a video creative."""

    asset_id: str
    ad_id: str
    asset_type: Literal["video"] = "video"
    duration_seconds: float = Field(ge=0.0)
    storyboard: list[StoryboardSegment] = Field(default_factory=list)
    hook_strength: float = Field(ge=0.0, le=1.0)
    message_clarity: float = Field(ge=0.0, le=1.0)
    product_visibility: float = Field(ge=0.0, le=1.0)
    cta_visibility: float = Field(ge=0.0, le=1.0)
    cta_timestamp_seconds: float | None = None
    campaign_alignment: float = Field(ge=0.0, le=1.0)
    creative_strengths: list[str] = Field(default_factory=list)
    creative_weaknesses: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    spoken_transcript: str | None = None
    transcript_status: str = "audio_transcript_unavailable"
    ocr_overlays: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    model_used: str
    asset_path: str = ""
    asset_sha256: str = ""
    prompt_hash: str = ""
    cache_hit: bool = False
    ocr_status: str = "ocr_unavailable"
    sampled_frame_timestamps: list[float] = Field(default_factory=list)
    sampled_frame_count: int = 0
    opening_hook: str | None = None
    closing_frame_summary: str | None = None


def _normalize_unit_score(value: Any, default: float = 0.5) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num > 1.0 and num <= 10.0:
        num = num / 10.0
    elif num > 10.0 and num <= 100.0:
        num = num / 100.0
    return round(min(1.0, max(0.0, num)), 4)


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


class _ImageVisionPayload(BaseModel):
    """Inner schema parsed from Vision LLM response for an image creative."""

    main_subject: str
    brand_visible: bool = False
    product_visible: bool = False
    headline: str | None = None
    cta: CreativeCTA = Field(default_factory=CreativeCTA)
    visual_hierarchy: VisualHierarchy = Field(
        default_factory=lambda: VisualHierarchy(primary_element="Not specified")
    )
    message_clarity: float = Field(default=0.5, ge=0.0, le=1.0)
    campaign_alignment: float = Field(default=0.5, ge=0.0, le=1.0)
    visual_quality: float = Field(default=0.5, ge=0.0, le=1.0)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    logo_placement: str | None = None
    offer_visibility: str | None = None
    distractions: list[str] = Field(default_factory=list)
    audience_relevance: str | float | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_llm_shapes(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "strengths" not in out and "creative_strengths" in out:
            out["strengths"] = out["creative_strengths"]
        if "weaknesses" not in out and "creative_weaknesses" in out:
            out["weaknesses"] = out["creative_weaknesses"]
        if isinstance(out.get("cta"), str):
            text = out["cta"].strip()
            out["cta"] = {"text": text or None, "visible": bool(text), "placement": None}
        if isinstance(out.get("visual_hierarchy"), str):
            out["visual_hierarchy"] = {"primary_element": out["visual_hierarchy"].strip() or "Main creative"}
        elif isinstance(out.get("visual_hierarchy"), list):
            items = [str(x).strip() for x in out["visual_hierarchy"] if str(x).strip()]
            out["visual_hierarchy"] = {
                "primary_element": items[0] if items else "Main creative",
                "secondary_element": items[1] if len(items) > 1 else None,
                "tertiary_element": items[2] if len(items) > 2 else None,
            }
        for score_key in ("message_clarity", "campaign_alignment", "visual_quality", "confidence"):
            if score_key in out:
                out[score_key] = _normalize_unit_score(out[score_key])
        for list_key in ("strengths", "weaknesses", "observations", "uncertainties", "distractions"):
            if list_key in out:
                out[list_key] = _coerce_str_list(out[list_key])
        if not str(out.get("main_subject") or "").strip():
            out["main_subject"] = "Visual creative asset"
        return out


class _VideoVisionPayload(BaseModel):
    """Inner schema parsed from Vision LLM response for a video storyboard."""

    storyboard: list[StoryboardSegment] = Field(default_factory=list)
    hook_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    message_clarity: float = Field(default=0.5, ge=0.0, le=1.0)
    product_visibility: float = Field(default=0.5, ge=0.0, le=1.0)
    cta_visibility: float = Field(default=0.5, ge=0.0, le=1.0)
    cta_timestamp_seconds: float | None = None
    campaign_alignment: float = Field(default=0.5, ge=0.0, le=1.0)
    creative_strengths: list[str] = Field(default_factory=list)
    creative_weaknesses: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainties: list[str] = Field(default_factory=list)
    opening_hook: str | None = None
    closing_frame_summary: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_llm_shapes(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "creative_strengths" not in out and "strengths" in out:
            out["creative_strengths"] = out["strengths"]
        if "creative_weaknesses" not in out and "weaknesses" in out:
            out["creative_weaknesses"] = out["weaknesses"]
        for score_key in (
            "hook_strength",
            "message_clarity",
            "product_visibility",
            "cta_visibility",
            "campaign_alignment",
            "confidence",
        ):
            if score_key in out:
                out[score_key] = _normalize_unit_score(out[score_key])
        for list_key in ("creative_strengths", "creative_weaknesses", "uncertainties"):
            if list_key in out:
                out[list_key] = _coerce_str_list(out[list_key])
        if isinstance(out.get("storyboard"), list):
            fixed_segments: list[dict[str, Any]] = []
            for idx, seg in enumerate(out["storyboard"]):
                if not isinstance(seg, dict):
                    continue
                s = dict(seg)
                start_val = max(0.0, float(s.get("start_seconds") or 0.0))
                end_val = max(start_val, float(s.get("end_seconds") or start_val))
                s["start_seconds"] = start_val
                s["end_seconds"] = end_val
                s["scene"] = str(s.get("scene") or f"Segment {idx + 1}")
                s["visual_description"] = str(
                    s.get("visual_description") or s.get("description") or s["scene"]
                )
                s["brand_visible"] = bool(s.get("brand_visible", False))
                fixed_segments.append(s)
            fixed_segments.sort(key=lambda seg: (seg["start_seconds"], seg["end_seconds"]))
            out["storyboard"] = fixed_segments
        return out


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_prompt_hash(
    *,
    system_prompt: str,
    asset_type: Literal["image", "video"],
    ad_id: str,
    campaign_context: Mapping[str, Any] | str | None,
    ad_metadata: Mapping[str, Any] | None,
    extra_options: Mapping[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "asset_type": asset_type,
        "system_prompt_sha256": _sha256_text(system_prompt),
        "ad_id": ad_id,
        "campaign_context": campaign_context,
        "ad_metadata": ad_metadata,
    }
    if extra_options:
        payload["extra_options"] = dict(extra_options)
    canonical = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True)
    return _sha256_text(canonical)


def _creative_cache_file(
    creative_cache_dir: Path,
    *,
    asset_type: Literal["image", "video"],
    asset_sha256: str,
    model_id: str,
    prompt_hash: str,
) -> Path:
    model_hash = _sha256_text(model_id)[:12]
    filename = f"{asset_type}_{asset_sha256[:16]}_{model_hash}_{prompt_hash[:16]}.json"
    return creative_cache_dir / filename


def _read_creative_cache(
    cache_file: Path,
    *,
    asset_sha256: str,
    model_id: str,
    prompt_hash: str,
    output_cls: type[ImageAnalysisOutput] | type[VideoStoryboardOutput],
) -> ImageAnalysisOutput | VideoStoryboardOutput | None:
    if not cache_file.is_file():
        return None
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        key = raw.get("cache_key") or {}
        if (
            key.get("asset_sha256") != asset_sha256
            or key.get("model_id") != model_id
            or key.get("prompt_hash") != prompt_hash
        ):
            return None
        model = output_cls.model_validate(raw["result"])
        return model.model_copy(update={"cache_hit": True})
    except Exception as exc:
        logger.warning("Ignoring corrupt creative cache entry %s: %s", cache_file.name, exc)
        return None


def _write_creative_cache(
    cache_file: Path,
    *,
    asset_sha256: str,
    model_id: str,
    prompt_hash: str,
    result: ImageAnalysisOutput | VideoStoryboardOutput,
) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "cache_key": {
            "asset_sha256": asset_sha256,
            "model_id": model_id,
            "prompt_hash": prompt_hash,
        },
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "result": result.model_copy(update={"cache_hit": False}).model_dump(mode="json"),
    }
    tmp_file = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_file.write_text(
        json.dumps(envelope, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_file, cache_file)


def _derive_ids(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    norm_path: str,
    asset_id: str | None,
    ad_id: str,
) -> tuple[str, str]:
    resolved_ad_id = ad_id.strip() if ad_id else ""
    if not resolved_ad_id and isinstance(asset, MediaAsset) and asset.ad_id:
        resolved_ad_id = asset.ad_id
    if asset_id and asset_id.strip():
        resolved_asset_id = asset_id.strip()
    elif isinstance(asset, (MediaAsset, MediaAssetRecord)) and resolved_ad_id:
        resolved_asset_id = f"{resolved_ad_id}:media_{asset.carousel_index}"
    elif resolved_ad_id:
        resolved_asset_id = f"{resolved_ad_id}:{Path(norm_path).name}"
    else:
        resolved_asset_id = norm_path
    return resolved_asset_id, resolved_ad_id


def _parse_vision_payload(
    response: Any,
    schema_cls: type[_ImageVisionPayload] | type[_VideoVisionPayload],
) -> _ImageVisionPayload | _VideoVisionPayload:
    parsed_model = getattr(response, "parsed_model", None)
    if isinstance(parsed_model, schema_cls):
        return parsed_model
    parsed_json = getattr(response, "parsed_json", None)
    if isinstance(parsed_json, dict):
        return schema_cls.model_validate(parsed_json)
    content = getattr(response, "content", "")
    extracted = extract_json_from_text(content)
    if not isinstance(extracted, dict):
        raise ValueError(f"Expected JSON object from vision model, got {type(extracted).__name__}")
    return schema_cls.model_validate(extracted)


def _build_image_user_prompt(
    *,
    ad_id: str,
    asset_path: str,
    ocr_result: OcrResult,
    campaign_context: Mapping[str, Any] | str | None,
    ad_metadata: Mapping[str, Any] | None,
    image_notes: list[str],
) -> str:
    ctx_payload = {
        "ad_id": ad_id,
        "asset_path": asset_path,
        "campaign_context": campaign_context,
        "ad_metadata": ad_metadata,
        "ocr_status": ocr_result.ocr_status,
        "ocr_text": ocr_result.text_lines,
        "preprocessing_notes": image_notes,
    }
    schema_desc = {
        "main_subject": "string",
        "brand_visible": "boolean",
        "product_visible": "boolean",
        "headline": "string or null",
        "cta": {"text": "string or null", "visible": "boolean", "placement": "string or null"},
        "visual_hierarchy": {
            "primary_element": "string",
            "secondary_element": "string or null",
            "tertiary_element": "string or null",
        },
        "message_clarity": "float between 0.0 and 1.0",
        "campaign_alignment": "float between 0.0 and 1.0",
        "visual_quality": "float between 0.0 and 1.0",
        "strengths": ["string"],
        "weaknesses": ["string"],
        "observations": ["string"],
        "uncertainties": ["string"],
        "confidence": "float between 0.0 and 1.0",
        "logo_placement": "string or null",
        "offer_visibility": "string or null",
        "distractions": ["string"],
    }
    return (
        "Analyze the attached advertising image strictly from visible evidence.\n"
        f"Context & OCR metadata: {json.dumps(ctx_payload, default=str, ensure_ascii=True)}\n"
        f"Return ONLY valid JSON matching this schema (scores in 0.0..1.0): "
        f"{json.dumps(schema_desc, ensure_ascii=True)}"
    )


def _build_video_user_prompt(
    *,
    ad_id: str,
    extracted: ExtractedVideoMedia,
    asr_result: AsrResult,
    ocr_overlays: list[str],
    ocr_status: str,
    campaign_context: Mapping[str, Any] | str | None,
    ad_metadata: Mapping[str, Any] | None,
) -> str:
    frame_timeline = [
        {
            "frame_order": i + 1,
            "timestamp_seconds": f.timestamp_seconds,
            "timestamp_label": f.timestamp_label,
            "selection_reason": f.selection_reason,
        }
        for i, f in enumerate(extracted.frames)
    ]
    ctx_payload = {
        "ad_id": ad_id,
        "asset_path": extracted.asset_path,
        "duration_seconds": extracted.duration_seconds,
        "frame_timeline": frame_timeline,
        "transcript_status": asr_result.transcript_status,
        "spoken_transcript": asr_result.transcript,
        "ocr_status": ocr_status,
        "ocr_overlays": ocr_overlays,
        "campaign_context": campaign_context,
        "ad_metadata": ad_metadata,
    }
    schema_desc = {
        "storyboard": [
            {
                "start_seconds": "float >= 0.0",
                "end_seconds": "float >= start_seconds",
                "scene": "string",
                "visual_description": "string",
                "text_overlay": "string or null",
                "brand_visible": "boolean",
            }
        ],
        "hook_strength": "float between 0.0 and 1.0",
        "message_clarity": "float between 0.0 and 1.0",
        "product_visibility": "float between 0.0 and 1.0",
        "cta_visibility": "float between 0.0 and 1.0",
        "cta_timestamp_seconds": "float or null",
        "campaign_alignment": "float between 0.0 and 1.0",
        "creative_strengths": ["string"],
        "creative_weaknesses": ["string"],
        "confidence": "float between 0.0 and 1.0",
        "uncertainties": ["string"],
        "opening_hook": "string or null",
        "closing_frame_summary": "string or null",
    }
    return (
        "Analyze the ordered video storyboard keyframes (attached chronologically) together with "
        "timestamps, OCR overlays, and transcript.\n"
        f"Video context: {json.dumps(ctx_payload, default=str, ensure_ascii=True)}\n"
        f"Return ONLY valid JSON matching this schema (scores in 0.0..1.0): "
        f"{json.dumps(schema_desc, ensure_ascii=True)}"
    )


def analyze_image_creative(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    asset_id: str | None = None,
    ad_id: str = "",
    campaign_context: Mapping[str, Any] | str | None = None,
    ad_metadata: Mapping[str, Any] | None = None,
    settings: Settings | None = None,
    llm_client: NVIDIANIMClient | Any | None = None,
    http_client: httpx.Client | None = None,
    run_ocr: bool = True,
    use_cache: bool = True,
    force_refresh: bool = False,
    request_id: str | None = None,
) -> ImageAnalysisOutput:
    """Analyze an image creative with OCR + Nemotron 3.5 Super VL and SHA-256 disk caching."""
    cfg = settings or get_settings()
    resolved = resolve_safe_media_path(asset, settings=cfg, expected_type="image")
    resolved_asset_id, resolved_ad_id = _derive_ids(
        asset, norm_path=resolved.norm_path, asset_id=asset_id, ad_id=ad_id
    )

    system_prompt = load_prompt("image_analysis_prompt")
    model_id = cfg.nvidia_vision_model
    prompt_hash = _compute_prompt_hash(
        system_prompt=system_prompt,
        asset_type="image",
        ad_id=resolved_ad_id,
        campaign_context=campaign_context,
        ad_metadata=ad_metadata,
    )
    cache_file = _creative_cache_file(
        cfg.creative_cache_dir,
        asset_type="image",
        asset_sha256=resolved.sha256,
        model_id=model_id,
        prompt_hash=prompt_hash,
    )

    if use_cache and not force_refresh:
        cached = _read_creative_cache(
            cache_file,
            asset_sha256=resolved.sha256,
            model_id=model_id,
            prompt_hash=prompt_hash,
            output_cls=ImageAnalysisOutput,
        )
        if isinstance(cached, ImageAnalysisOutput):
            return cached.model_copy(
                update={
                    "asset_id": resolved_asset_id,
                    "ad_id": resolved_ad_id,
                    "cache_hit": True,
                }
            )

    prepared = load_and_prepare_image(asset, settings=cfg)
    client = llm_client or NVIDIANIMClient(settings=cfg)
    ledger = getattr(client, "ledger", None)
    ledger_arg = ledger if isinstance(ledger, TokenUsageLedger) else None

    if run_ocr:
        ocr_res = run_ocr_on_image(
            prepared,
            settings=cfg,
            http_client=http_client,
            ledger=ledger_arg,
            request_id=request_id,
        )
    else:
        ocr_res = OcrResult(ocr_status="ocr_unavailable")

    user_prompt = _build_image_user_prompt(
        ad_id=resolved_ad_id,
        asset_path=prepared.asset_path,
        ocr_result=ocr_res,
        campaign_context=campaign_context,
        ad_metadata=ad_metadata,
        image_notes=prepared.notes,
    )
    llm_resp = client.vision_complete(
        user_prompt,
        images=[prepared.base64_data_url],
        system_prompt=system_prompt,
        model=model_id,
        response_schema=_ImageVisionPayload,
        expect_json=True,
        request_id=request_id,
    )
    parsed = _parse_vision_payload(llm_resp, _ImageVisionPayload)
    if not isinstance(parsed, _ImageVisionPayload):
        raise TypeError(f"Expected _ImageVisionPayload, got {type(parsed).__name__}")

    uncertainties = list(parsed.uncertainties)
    if ocr_res.ocr_status == "ocr_unavailable":
        uncertainties.append("OCR service unavailable; text evaluation relies on vision model only.")
    for note in prepared.notes:
        if "Low-resolution" in note or "Low edge sharpness" in note:
            uncertainties.append(note)

    output = ImageAnalysisOutput(
        asset_id=resolved_asset_id,
        ad_id=resolved_ad_id,
        asset_type="image",
        main_subject=parsed.main_subject,
        brand_visible=parsed.brand_visible,
        product_visible=parsed.product_visible,
        headline=parsed.headline,
        cta=parsed.cta,
        visual_hierarchy=parsed.visual_hierarchy,
        message_clarity=parsed.message_clarity,
        campaign_alignment=parsed.campaign_alignment,
        visual_quality=parsed.visual_quality,
        strengths=parsed.strengths,
        weaknesses=parsed.weaknesses,
        observations=parsed.observations,
        uncertainties=list(dict.fromkeys(uncertainties)),
        confidence=parsed.confidence,
        ocr_text=ocr_res.text_lines,
        ocr_status=ocr_res.ocr_status,
        logo_placement=parsed.logo_placement,
        offer_visibility=parsed.offer_visibility,
        distractions=parsed.distractions,
        model_used=getattr(llm_resp, "model", None) or model_id,
        asset_path=prepared.asset_path,
        asset_sha256=prepared.sha256,
        prompt_hash=prompt_hash,
        cache_hit=False,
        image_width=prepared.width,
        image_height=prepared.height,
        audience_relevance=parsed.audience_relevance,
    )

    if use_cache:
        _write_creative_cache(
            cache_file,
            asset_sha256=resolved.sha256,
            model_id=model_id,
            prompt_hash=prompt_hash,
            result=output,
        )
    return output


def _collect_video_frame_ocr(
    extracted: ExtractedVideoMedia,
    *,
    settings: Settings,
    http_client: httpx.Client | None,
    ledger: TokenUsageLedger | None,
    request_id: str | None,
) -> tuple[list[str], str]:
    """Run OCR across representative video frames, stopping early if backend is unavailable."""
    if not extracted.frames:
        return [], "ocr_unavailable"

    frames_for_ocr = extracted.frames
    if len(frames_for_ocr) > 3:
        frames_for_ocr = [
            frames_for_ocr[0],
            frames_for_ocr[len(frames_for_ocr) // 2],
            frames_for_ocr[-1],
        ]

    overlays: list[str] = []
    seen: set[str] = set()
    any_ok = False
    for idx, frame in enumerate(frames_for_ocr):
        ocr_res = run_ocr_on_image(
            frame.image_bytes,
            settings=settings,
            http_client=http_client,
            ledger=ledger,
            request_id=request_id,
        )
        if ocr_res.ocr_status == "ocr_unavailable":
            if idx == 0 and not any_ok:
                return [], "ocr_unavailable"
            continue
        any_ok = True
        for line in ocr_res.text_lines:
            if line not in seen:
                seen.add(line)
                overlays.append(line)

    if not any_ok:
        return [], "ocr_unavailable"
    return overlays, ("ok" if overlays else "no_text_detected")


def analyze_video_creative(
    asset: str | Path | MediaAsset | MediaAssetRecord,
    *,
    asset_id: str | None = None,
    ad_id: str = "",
    campaign_context: Mapping[str, Any] | str | None = None,
    ad_metadata: Mapping[str, Any] | None = None,
    settings: Settings | None = None,
    llm_client: NVIDIANIMClient | Any | None = None,
    http_client: httpx.Client | None = None,
    run_ocr: bool = True,
    run_asr: bool = True,
    max_frames: int | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    request_id: str | None = None,
) -> VideoStoryboardOutput:
    """Analyze a video creative via storyboard keyframes, OCR, ASR, and SHA-256 disk caching."""
    cfg = settings or get_settings()
    resolved = resolve_safe_media_path(asset, settings=cfg, expected_type="video")
    resolved_asset_id, resolved_ad_id = _derive_ids(
        asset, norm_path=resolved.norm_path, asset_id=asset_id, ad_id=ad_id
    )

    system_prompt = load_prompt("video_analysis_prompt")
    model_id = cfg.nvidia_vision_model
    effective_max_frames = max(
        1, cfg.max_video_frames if max_frames is None else int(max_frames)
    )
    prompt_hash = _compute_prompt_hash(
        system_prompt=system_prompt,
        asset_type="video",
        ad_id=resolved_ad_id,
        campaign_context=campaign_context,
        ad_metadata=ad_metadata,
        extra_options={
            "max_frames": effective_max_frames,
            "run_ocr": run_ocr,
            "run_asr": run_asr,
        },
    )
    cache_file = _creative_cache_file(
        cfg.creative_cache_dir,
        asset_type="video",
        asset_sha256=resolved.sha256,
        model_id=model_id,
        prompt_hash=prompt_hash,
    )

    if use_cache and not force_refresh:
        cached = _read_creative_cache(
            cache_file,
            asset_sha256=resolved.sha256,
            model_id=model_id,
            prompt_hash=prompt_hash,
            output_cls=VideoStoryboardOutput,
        )
        if isinstance(cached, VideoStoryboardOutput):
            return cached.model_copy(
                update={
                    "asset_id": resolved_asset_id,
                    "ad_id": resolved_ad_id,
                    "cache_hit": True,
                }
            )

    extracted = extract_video_frames_and_audio(
        asset,
        settings=cfg,
        max_frames=max_frames,
    )
    client = llm_client or NVIDIANIMClient(settings=cfg)
    ledger = getattr(client, "ledger", None)
    ledger_arg = ledger if isinstance(ledger, TokenUsageLedger) else None

    if run_ocr:
        ocr_overlays, ocr_status = _collect_video_frame_ocr(
            extracted,
            settings=cfg,
            http_client=http_client,
            ledger=ledger_arg,
            request_id=request_id,
        )
    else:
        ocr_overlays, ocr_status = [], "ocr_unavailable"

    if not extracted.has_audio_stream or extracted.audio_wav_path is None:
        if extracted.audio_extraction_status == "no_audio_stream":
            asr_res = AsrResult(
                transcript_status="no_audio_stream",
                transcript=None,
                model=cfg.nvidia_asr_model,
                provider="none",
            )
        else:
            asr_res = AsrResult(
                transcript_status="audio_transcript_unavailable",
                transcript=None,
                model=cfg.nvidia_asr_model,
                provider="none",
                error="; ".join(extracted.notes) or "Audio extraction unavailable.",
            )
    elif run_asr:
        asr_res = transcribe_audio_file(
            extracted.audio_wav_path,
            settings=cfg,
            http_client=http_client,
            ledger=ledger_arg,
            request_id=request_id,
        )
    else:
        asr_res = AsrResult(
            transcript_status="audio_transcript_unavailable",
            transcript=None,
            model=cfg.nvidia_asr_model,
            provider="disabled",
        )

    user_prompt = _build_video_user_prompt(
        ad_id=resolved_ad_id,
        extracted=extracted,
        asr_result=asr_res,
        ocr_overlays=ocr_overlays,
        ocr_status=ocr_status,
        campaign_context=campaign_context,
        ad_metadata=ad_metadata,
    )
    llm_resp = client.vision_complete(
        user_prompt,
        storyboard_frames=[frame.base64_data_url for frame in extracted.frames],
        system_prompt=system_prompt,
        model=model_id,
        response_schema=_VideoVisionPayload,
        expect_json=True,
        request_id=request_id,
    )
    parsed = _parse_vision_payload(llm_resp, _VideoVisionPayload)
    if not isinstance(parsed, _VideoVisionPayload):
        raise TypeError(f"Expected _VideoVisionPayload, got {type(parsed).__name__}")

    uncertainties = list(parsed.uncertainties)
    if asr_res.transcript_status == "audio_transcript_unavailable":
        uncertainties.append("Audio transcript unavailable; spoken messaging could not be transcribed.")
    if ocr_status == "ocr_unavailable":
        uncertainties.append("OCR unavailable; text overlays reflect vision frame observations only.")

    output = VideoStoryboardOutput(
        asset_id=resolved_asset_id,
        ad_id=resolved_ad_id,
        asset_type="video",
        duration_seconds=extracted.duration_seconds,
        storyboard=parsed.storyboard,
        hook_strength=parsed.hook_strength,
        message_clarity=parsed.message_clarity,
        product_visibility=parsed.product_visibility,
        cta_visibility=parsed.cta_visibility,
        cta_timestamp_seconds=parsed.cta_timestamp_seconds,
        campaign_alignment=parsed.campaign_alignment,
        creative_strengths=parsed.creative_strengths,
        creative_weaknesses=parsed.creative_weaknesses,
        confidence=parsed.confidence,
        spoken_transcript=asr_res.transcript,
        transcript_status=asr_res.transcript_status,
        ocr_overlays=ocr_overlays,
        uncertainties=list(dict.fromkeys(uncertainties)),
        model_used=getattr(llm_resp, "model", None) or model_id,
        asset_path=extracted.asset_path,
        asset_sha256=extracted.sha256,
        prompt_hash=prompt_hash,
        cache_hit=False,
        ocr_status=ocr_status,
        sampled_frame_timestamps=[f.timestamp_seconds for f in extracted.frames],
        sampled_frame_count=len(extracted.frames),
        opening_hook=parsed.opening_hook,
        closing_frame_summary=parsed.closing_frame_summary,
    )

    if use_cache:
        _write_creative_cache(
            cache_file,
            asset_sha256=resolved.sha256,
            model_id=model_id,
            prompt_hash=prompt_hash,
            result=output,
        )
    return output
