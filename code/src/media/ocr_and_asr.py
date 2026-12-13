"""NVIDIA NIM OCR (nemotron-ocr-v2 / paddleocr / optional Tesseract) and Parakeet ASR."""

from __future__ import annotations

import io
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from data_foundation.models import MediaAssetRecord
from src.config import Settings, get_settings
from src.data.canonical_models import MediaAsset
from src.llm.llm_client import TokenUsageLedger
from src.llm.retry_handler import RetryConfig, redact_secrets, run_with_nim_retry
from src.media.asset_loader import (
    MediaNotFoundError,
    PreparedImage,
    encode_image_bytes_to_data_url,
    load_and_prepare_image,
)

logger = logging.getLogger(__name__)
_UNAVAILABLE_ASR_LOCK = threading.Lock()
_UNAVAILABLE_ASR_URLS: set[str] = set()

_PLACEHOLDER_KEYS: frozenset[str] = frozenset(
    {
        "",
        "your_nvidia_api_key_here",
        "<your-api-key>",
        "your-api-key",
        "changeme",
        "replace_me",
    }
)


class OcrResult(BaseModel):
    """Structured OCR output with explicit degradation status."""

    ocr_status: Literal["ok", "no_text_detected", "ocr_unavailable"]
    text_lines: list[str] = Field(default_factory=list)
    full_text: str = ""
    provider: str = "unavailable"
    model: str | None = None
    confidences: list[float] = Field(default_factory=list)
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


class AsrResult(BaseModel):
    """Structured ASR output with explicit audio_transcript_unavailable handling."""

    transcript_status: Literal[
        "ok",
        "empty_audio_transcript",
        "no_audio_stream",
        "audio_transcript_unavailable",
    ]
    transcript: str | None = None
    model: str = ""
    provider: str = "nvidia_asr"
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


def _has_valid_api_key(api_key: str | None) -> bool:
    cleaned = (api_key or "").strip()
    return bool(cleaned) and cleaned.lower() not in _PLACEHOLDER_KEYS


def _infer_ocr_model_id(url: str) -> str:
    lowered = url.lower()
    if "nemotron-ocr-v2" in lowered:
        return "nvidia/nemotron-ocr-v2"
    if "paddleocr" in lowered:
        return "baidu/paddleocr"
    parts = [p for p in url.rstrip("/").split("/") if p]
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return url


def _extract_ocr_texts_from_payload(payload: Any) -> tuple[list[str], list[float]]:
    """Parse text lines and optional confidence scores from NVIDIA OCR response shapes."""
    lines: list[str] = []
    confidences: list[float] = []

    def _add_line(raw_text: Any, raw_conf: Any = None) -> None:
        if isinstance(raw_text, str):
            cleaned = raw_text.strip()
            if cleaned:
                lines.append(cleaned)
                if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
                    confidences.append(float(raw_conf))

    if isinstance(payload, dict):
        data_items = payload.get("data")
        if isinstance(data_items, list):
            for entry in data_items:
                if not isinstance(entry, dict):
                    continue
                detections = entry.get("text_detections") or entry.get("detections")
                if isinstance(detections, list):
                    for det in detections:
                        if not isinstance(det, dict):
                            continue
                        pred = det.get("text_prediction")
                        if isinstance(pred, dict):
                            _add_line(pred.get("text"), pred.get("confidence"))
                        elif "text" in det:
                            _add_line(det.get("text"), det.get("confidence"))
                for key in ("texts", "lines"):
                    vals = entry.get(key)
                    if isinstance(vals, list):
                        for val in vals:
                            _add_line(val)
                if "text" in entry:
                    _add_line(entry.get("text"), entry.get("confidence"))

        for key in ("results", "predictions"):
            items = payload.get(key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        _add_line(item.get("text"), item.get("confidence"))
                    elif isinstance(item, str):
                        _add_line(item)

        if "text" in payload and not lines:
            _add_line(payload.get("text"), payload.get("confidence"))
        for key in ("texts", "lines"):
            vals = payload.get(key)
            if isinstance(vals, list) and not lines:
                for val in vals:
                    _add_line(val)

    deduped: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            deduped.append(ln)
    return deduped, confidences


def _extract_transcript_from_payload(payload: Any) -> str | None:
    if isinstance(payload, dict):
        for key in ("text", "transcript"):
            val = payload.get(key)
            if isinstance(val, str):
                return val.strip()
        results = payload.get("results")
        if isinstance(results, list):
            parts = [
                str(item.get("transcript") or item.get("text") or "").strip()
                for item in results
                if isinstance(item, dict)
            ]
            joined = " ".join(p for p in parts if p)
            return joined
    if isinstance(payload, str):
        return payload.strip()
    return None


def _coerce_image_payload(
    image: PreparedImage | bytes | str | Path | MediaAsset | MediaAssetRecord,
    *,
    settings: Settings,
) -> tuple[bytes, str]:
    if isinstance(image, PreparedImage):
        data_url = image.base64_data_url or encode_image_bytes_to_data_url(
            image.image_bytes, image.mime_type
        )
        return image.image_bytes, data_url
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
        return raw, encode_image_bytes_to_data_url(raw, "image/jpeg")
    prepared = load_and_prepare_image(image, settings=settings)
    return prepared.image_bytes, prepared.base64_data_url


def _post_json_with_retry(
    client: httpx.Client,
    *,
    url: str,
    headers: dict[str, str],
    json_body: dict[str, Any],
    timeout_s: float,
    retry_config: RetryConfig,
    sleep_fn: Callable[[float], None] | None,
    secrets: Sequence[str],
) -> httpx.Response:
    def _send() -> httpx.Response:
        resp = client.post(url, headers=headers, json=json_body, timeout=timeout_s)
        resp.raise_for_status()
        return resp

    return run_with_nim_retry(
        _send,
        config=retry_config,
        sleep_fn=sleep_fn,
        secrets=secrets,
    )


def run_ocr_on_image(
    image: PreparedImage | bytes | str | Path | MediaAsset | MediaAssetRecord,
    *,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
    ledger: TokenUsageLedger | None = None,
    request_id: str | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> OcrResult:
    """Run NVIDIA OCR (nemotron-ocr-v2 -> paddleocr) with optional Tesseract & graceful fallback."""
    cfg = settings or get_settings()
    image_bytes, data_url = _coerce_image_payload(image, settings=cfg)
    warnings: list[str] = []
    api_key = cfg.nvidia_api_key.strip()
    retry_cfg = RetryConfig(max_retries=cfg.llm_max_retries)
    secrets = (api_key,) if api_key else ()

    if _has_valid_api_key(api_key):
        endpoints = [
            (cfg.nvidia_ocr_url.strip(), "nvidia_nemotron_ocr_v2"),
            (cfg.nvidia_ocr_fallback_url.strip(), "nvidia_paddleocr"),
        ]
        own_client = http_client is None
        client = http_client or httpx.Client(timeout=float(cfg.llm_timeout_seconds))
        try:
            for url, provider_name in endpoints:
                if not url:
                    continue
                model_id = _infer_ocr_model_id(url)
                t0 = time.perf_counter()
                try:
                    resp = _post_json_with_retry(
                        client,
                        url=url,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Accept": "application/json",
                            "Content-Type": "application/json",
                        },
                        json_body={"input": [{"type": "image_url", "url": data_url}]},
                        timeout_s=float(cfg.llm_timeout_seconds),
                        retry_config=retry_cfg,
                        sleep_fn=sleep_fn,
                        secrets=secrets,
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    payload = resp.json()
                    lines, confs = _extract_ocr_texts_from_payload(payload)
                    if ledger is not None:
                        ledger.record_call(
                            model=model_id,
                            prompt_tokens=0,
                            completion_tokens=0,
                            latency_ms=latency_ms,
                            request_id=request_id,
                        )
                    return OcrResult(
                        ocr_status="ok" if lines else "no_text_detected",
                        text_lines=lines,
                        full_text="\n".join(lines),
                        provider=provider_name,
                        model=model_id,
                        confidences=confs,
                        warnings=warnings,
                    )
                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    if ledger is not None:
                        ledger.record_error(
                            model=model_id,
                            error_type=type(exc).__name__,
                            latency_ms=latency_ms,
                            request_id=request_id,
                        )
                    safe_err = redact_secrets(str(exc), secrets=secrets)
                    msg = f"{provider_name} failed ({type(exc).__name__}): {safe_err}"
                    logger.warning("OCR backend fallback triggered: %s", msg)
                    warnings.append(msg)
        finally:
            if own_client:
                client.close()
    else:
        warnings.append("NVIDIA_API_KEY unconfigured; skipped remote OCR endpoints.")

    # Optional pytesseract fallback ONLY when settings.tesseract_cmd exists on disk
    tess_cmd = cfg.tesseract_cmd.strip()
    if tess_cmd and Path(tess_cmd).is_file():
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = tess_cmd
            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                raw_text = pytesseract.image_to_string(pil_img)
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            return OcrResult(
                ocr_status="ok" if lines else "no_text_detected",
                text_lines=lines,
                full_text="\n".join(lines),
                provider="pytesseract",
                model="tesseract",
                warnings=warnings,
            )
        except Exception as exc:
            warnings.append(f"pytesseract failed ({type(exc).__name__}): {exc}")

    return OcrResult(
        ocr_status="ocr_unavailable",
        text_lines=[],
        full_text="",
        provider="unavailable",
        model=None,
        error=warnings[-1] if warnings else "No OCR backend available.",
        warnings=warnings,
    )


def transcribe_audio_file(
    audio_path: Path | str | None,
    *,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
    ledger: TokenUsageLedger | None = None,
    request_id: str | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> AsrResult:
    """Transcribe a mono 16kHz WAV file via NVIDIA ASR, degrading gracefully if unavailable."""
    cfg = settings or get_settings()
    model_id = cfg.nvidia_asr_model.strip() or "nvidia/parakeet-tdt-0.6b-v3"

    if audio_path is None:
        return AsrResult(
            transcript_status="no_audio_stream",
            transcript=None,
            model=model_id,
            provider="none",
        )

    wav_file = Path(audio_path)
    if not wav_file.is_file():
        raise MediaNotFoundError(f"Audio file not found: {wav_file}")

    api_key = cfg.nvidia_api_key.strip()
    if not _has_valid_api_key(api_key):
        return AsrResult(
            transcript_status="audio_transcript_unavailable",
            transcript=None,
            model=model_id,
            provider="nvidia_asr",
            error="NVIDIA_API_KEY unconfigured for ASR.",
            warnings=["NVIDIA_API_KEY unconfigured; ASR skipped."],
        )

    asr_url = cfg.nvidia_asr_url.strip()
    if not asr_url:
        return AsrResult(
            transcript_status="audio_transcript_unavailable",
            transcript=None,
            model=model_id,
            provider="nvidia_asr",
            error="NVIDIA_ASR_URL is empty.",
            warnings=["NVIDIA_ASR_URL is empty; ASR skipped."],
        )

    if http_client is None:
        with _UNAVAILABLE_ASR_LOCK:
            is_unavailable = asr_url in _UNAVAILABLE_ASR_URLS
        if is_unavailable:
            msg = f"NVIDIA ASR unavailable (cached 404/405 for {asr_url})"
            return AsrResult(
                transcript_status="audio_transcript_unavailable",
                transcript=None,
                model=model_id,
                provider="nvidia_asr",
                error=msg,
                warnings=[msg],
            )

    wav_bytes = wav_file.read_bytes()
    secrets = (api_key,)
    retry_cfg = RetryConfig(max_retries=cfg.llm_max_retries)
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=float(cfg.llm_timeout_seconds))

    def _send_asr() -> httpx.Response:
        resp = client.post(
            asr_url,
            headers={"Authorization": f"Bearer {api_key}"},
            data={"model": model_id, "response_format": "json"},
            files={"file": (wav_file.name, wav_bytes, "audio/wav")},
            timeout=float(cfg.llm_timeout_seconds),
        )
        resp.raise_for_status()
        return resp

    t0 = time.perf_counter()
    try:
        resp = run_with_nim_retry(
            _send_asr,
            config=retry_cfg,
            sleep_fn=sleep_fn,
            secrets=secrets,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload = resp.json()
        transcript = _extract_transcript_from_payload(payload)
        if ledger is not None:
            ledger.record_call(
                model=model_id,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=latency_ms,
                request_id=request_id,
            )
        if not transcript:
            return AsrResult(
                transcript_status="empty_audio_transcript",
                transcript="",
                model=model_id,
                provider="nvidia_asr",
            )
        return AsrResult(
            transcript_status="ok",
            transcript=transcript,
            model=model_id,
            provider="nvidia_asr",
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if (
            http_client is None
            and isinstance(exc, httpx.HTTPStatusError)
            and exc.response is not None
            and exc.response.status_code in (404, 405)
        ):
            with _UNAVAILABLE_ASR_LOCK:
                _UNAVAILABLE_ASR_URLS.add(asr_url)
        if ledger is not None:
            ledger.record_error(
                model=model_id,
                error_type=type(exc).__name__,
                latency_ms=latency_ms,
                request_id=request_id,
            )
        safe_err = redact_secrets(str(exc), secrets=secrets)
        msg = f"NVIDIA ASR unavailable ({type(exc).__name__}): {safe_err}"
        logger.warning("ASR degraded gracefully: %s", msg)
        return AsrResult(
            transcript_status="audio_transcript_unavailable",
            transcript=None,
            model=model_id,
            provider="nvidia_asr",
            error=msg,
            warnings=[msg],
        )
    finally:
        if own_client:
            client.close()
