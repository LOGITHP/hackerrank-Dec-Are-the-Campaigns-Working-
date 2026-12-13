"""TDD tests for Task 2: NVIDIA NIM LLM client, Tenacity retry handler, and token/cost ledger."""

from __future__ import annotations

import base64
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from langchain_core.tools import tool as lc_tool
from PIL import Image
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.llm import (
    CapabilityError,
    LLMResponse,
    MissingAPIKeyError,
    ModelCapabilities,
    ModelPricing,
    NVIDIANIMClient,
    StructuredOutputError,
    TokenUsageLedger,
    redact_secrets,
    with_nim_retry,
)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base = get_settings()
    data = base.model_dump()
    data.update(
        {
            "cache_dir": tmp_path / ".data_cache",
            "nvidia_api_key": "nvapi-test-key-12345",
            "nvidia_base_url": "https://integrate.api.nvidia.com/v1",
            "nvidia_main_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia_vision_model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "llm_timeout_seconds": 30,
            "llm_max_retries": 3,
        }
    )
    data.update(overrides)
    return Settings(**data)


def _make_completion(
    content: str = "ok",
    *,
    model: str = "nvidia/nemotron-3.5-lightning-30b-a3b",
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    tool_calls: list[Any] | None = None,
    finish_reason: str = "stop",
    response_id: str = "chatcmpl-test-1",
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(
        id=response_id,
        model=model,
        choices=[choice],
        usage=usage,
    )


def _http_response(status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req, headers=headers or {})


class _SampleDecisionSchema(BaseModel):
    case_id: str
    approved: bool
    confidence: float = Field(ge=0.0, le=1.0)


def test_missing_api_key_raises_and_secrets_never_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    for bad_key in ("", "   ", "your_nvidia_api_key_here"):
        settings = _make_settings(tmp_path, nvidia_api_key=bad_key)
        with pytest.raises(MissingAPIKeyError):
            NVIDIANIMClient(settings=settings)

    secret = "nvapi-ultra-secret-token-987654"
    settings = _make_settings(tmp_path, nvidia_api_key=secret)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])
    mock_openai.chat.completions.create.side_effect = [
        openai.RateLimitError(
            f"Upstream rejected Authorization: Bearer {secret}",
            response=_http_response(429),
            body={"error": f"bad token {secret}"},
        ),
        _make_completion('{"ok": true}', prompt_tokens=12, completion_tokens=6),
    ]

    with caplog.at_level(logging.WARNING):
        client = NVIDIANIMClient(
            settings=settings,
            client=mock_openai,
            sleep_fn=lambda _: None,
        )
        assert secret not in repr(client)
        resp = client.chat_complete([{"role": "user", "content": "ping"}], expect_json=True)
        assert resp.parsed_json == {"ok": True}

    combined_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert secret not in combined_logs
    assert secret not in redact_secrets(f"Bearer {secret} and {secret}", secrets=[secret])


def test_retry_handler_backoff_on_429_503_and_no_retry_on_400():
    sleep_calls: list[float] = []
    attempts = {"count": 0}

    @with_nim_retry(
        max_retries=3,
        min_wait_seconds=0.1,
        max_wait_seconds=2.0,
        jitter_seconds=0.0,
        sleep_fn=sleep_calls.append,
    )
    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise openai.RateLimitError(
                "429 rate limited",
                response=_http_response(429, headers={"Retry-After": "0.5"}),
                body=None,
            )
        if attempts["count"] == 2:
            raise openai.InternalServerError(
                "503 service unavailable",
                response=_http_response(503),
                body=None,
            )
        return "recovered"

    assert flaky_call() == "recovered"
    assert attempts["count"] == 3
    assert len(sleep_calls) == 2
    assert sleep_calls[0] >= 0.5  # respected Retry-After
    assert sleep_calls[1] >= 0.2  # exponential step 2

    non_retry_attempts = {"count": 0}

    @with_nim_retry(max_retries=3, min_wait_seconds=0.1, sleep_fn=sleep_calls.append)
    def bad_request_call() -> str:
        non_retry_attempts["count"] += 1
        raise openai.BadRequestError(
            "400 invalid payload",
            response=_http_response(400),
            body=None,
        )

    with pytest.raises(openai.BadRequestError):
        bad_request_call()
    assert non_retry_attempts["count"] == 1

    timeout_attempts = {"count": 0}
    req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")

    @with_nim_retry(max_retries=2, min_wait_seconds=0.05, sleep_fn=lambda _: None)
    def always_timeout() -> str:
        timeout_attempts["count"] += 1
        raise openai.APITimeoutError(request=req)

    with pytest.raises(openai.APITimeoutError):
        always_timeout()
    assert timeout_attempts["count"] == 3  # 1 initial + 2 retries


def test_chat_complete_json_extraction_and_validation_recovery(tmp_path: Path):
    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])
    # Attempt 1 returns fenced JSON missing required field & out-of-range confidence;
    # Attempt 2 (repair turn) returns valid JSON wrapped in <think> + prose.
    mock_openai.chat.completions.create.side_effect = [
        _make_completion(
            "```json\n{\"case_id\": \"case_01\", \"confidence\": 2.5,}\n```",
            prompt_tokens=150,
            completion_tokens=40,
        ),
        _make_completion(
            "<think>Fixing schema violation</think>\nHere is the corrected JSON:\n"
            '{"case_id": "case_01", "approved": true, "confidence": 0.92}',
            prompt_tokens=200,
            completion_tokens=30,
        ),
    ]

    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)
    resp = client.chat_complete(
        [{"role": "user", "content": "Evaluate case_01"}],
        response_schema=_SampleDecisionSchema,
        max_validation_retries=1,
        request_id="case_01",
    )

    assert isinstance(resp, LLMResponse)
    assert resp.parsed_json == {"case_id": "case_01", "approved": True, "confidence": 0.92}
    assert resp.prompt_tokens == 350
    assert resp.completion_tokens == 70
    assert resp.estimated_cost_usd > Decimal("0")
    assert mock_openai.chat.completions.create.call_count == 2

    # Exhausting validation retries raises StructuredOutputError
    mock_openai.chat.completions.create.side_effect = [
        _make_completion("not json at all"),
        _make_completion("still broken {"),
    ]
    with pytest.raises(StructuredOutputError):
        client.chat_complete(
            [{"role": "user", "content": "bad"}],
            response_schema=_SampleDecisionSchema,
            max_validation_retries=1,
            request_id="case_02",
        )


def test_chat_with_tools_parses_tool_calls_and_tracks_ledger(tmp_path: Path):
    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])

    tool_call = SimpleNamespace(
        id="call_abc123",
        type="function",
        function=SimpleNamespace(
            name="get_case_scopes",
            arguments='{"case_id": "case_01", "eligible_only": true}',
        ),
    )
    mock_openai.chat.completions.create.return_value = _make_completion(
        content="",
        tool_calls=[tool_call],
        prompt_tokens=220,
        completion_tokens=35,
        finish_reason="tool_calls",
    )

    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_case_scopes",
                "description": "Retrieve scopes for a case.",
                "parameters": {"type": "object", "properties": {"case_id": {"type": "string"}}},
            },
        }
    ]
    resp = client.chat_with_tools(
        [{"role": "user", "content": "Load scopes for case_01"}],
        tools=tools,
        request_id="case_01",
    )

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc123"
    assert resp.tool_calls[0].name == "get_case_scopes"
    assert resp.tool_calls[0].arguments == {"case_id": "case_01", "eligible_only": True}
    assert resp.tool_calls[0]["name"] == "get_case_scopes"

    summary = client.get_usage_summary()
    assert summary.total_calls == 1
    assert summary.total_prompt_tokens == 220
    assert summary.total_completion_tokens == 35
    assert summary.total_tokens == 255


def test_check_model_capabilities_caches_and_does_not_guess_from_name(tmp_path: Path):
    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="custom/unverified-vl-video-100b"),
            SimpleNamespace(
                id="nvidia/nemotron-3.5-super-vl-120b-a12b",
                modalities=["text", "image"],
            ),
        ]
    )

    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)

    # Even though "vl" and "video" appear in the model ID, we must NOT assume image/video support
    unknown_caps = client.check_model_capabilities("custom/unverified-vl-video-100b")
    assert isinstance(unknown_caps, ModelCapabilities)
    assert unknown_caps.available is True
    assert unknown_caps.supports_image is False
    assert unknown_caps.supports_video is False

    vl_caps = client.check_model_capabilities("nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert vl_caps.available is True
    assert vl_caps.supports_image is True
    assert vl_caps.supports_video is False

    # Cached `/models` call should not re-query API on subsequent checks
    _ = client.check_model_capabilities("nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert mock_openai.models.list.call_count == 1

    # Missing model from `/models` reports available=False
    missing_caps = client.check_model_capabilities("nvidia/nonexistent-model")
    assert missing_caps.available is False

    # Force refresh queries `/models` again
    _ = client.check_model_capabilities("nvidia/nemotron-3.5-super-vl-120b-a12b", force_refresh=True)
    assert mock_openai.models.list.call_count == 2


def test_vision_complete_fallback_routing_and_storyboard_mode(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (16, 16), color=(10, 120, 220)).save(img_path)

    primary_vl = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    fallback_vl = "meta/llama-3.2-90b-vision-instruct"

    settings = _make_settings(tmp_path, nvidia_vision_model=primary_vl)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id=primary_vl, modalities=["text", "image", "video"]),
            SimpleNamespace(id=fallback_vl, modalities=["text", "image"]),
        ]
    )
    video_400_triggered = {"count": 0}

    def completions_side_effect(**kwargs: Any) -> SimpleNamespace:
        used_model = kwargs["model"]
        content_parts = kwargs["messages"][-1]["content"]
        has_video = any(isinstance(p, dict) and p.get("type") == "video_url" for p in content_parts)
        if has_video:
            video_400_triggered["count"] += 1
            raise openai.BadRequestError(
                "video_url input not supported by this model",
                response=_http_response(400),
                body={"error": "unsupported video_url"},
            )
        if used_model == primary_vl:
            raise openai.BadRequestError(
                "image payload rejected by primary endpoint",
                response=_http_response(400),
                body={"error": "image rejected"},
            )
        return _make_completion(
            '{"main_subject": "iced coffee cup", "brand_visible": true}',
            model=used_model,
            prompt_tokens=300,
            completion_tokens=45,
        )

    mock_openai.chat.completions.create.side_effect = completions_side_effect

    client = NVIDIANIMClient(
        settings=settings,
        client=mock_openai,
        fallback_vision_models=[fallback_vl],
        capability_registry={
            primary_vl: ModelCapabilities(
                model_id=primary_vl,
                available=True,
                supports_text=True,
                supports_image=True,
                supports_video=True,
            ),
            fallback_vl: ModelCapabilities(
                model_id=fallback_vl,
                available=True,
                supports_text=True,
                supports_image=True,
                supports_video=False,
            ),
        },
        sleep_fn=lambda _: None,
    )

    # 1) Primary rejects image -> routes to fallback_vl and caches rejection
    resp_img = client.vision_complete(
        "Describe this ad image in JSON.",
        images=[img_path],
        expect_json=True,
        request_id="case_01",
    )
    assert resp_img.fallback_used is True
    assert resp_img.model == fallback_vl
    assert resp_img.parsed_json == {"main_subject": "iced coffee cup", "brand_visible": True}

    # Verify runtime rejection was cached so primary is not probed again on next image call
    primary_caps = client.check_model_capabilities(primary_vl)
    assert primary_caps.supports_image is False

    # 2) Video input rejected at runtime -> caches video unsupported & falls back to storyboard frames
    resp_vid = client.vision_complete(
        "Analyze this video ad in JSON.",
        video_url="https://example.invalid/ad.mp4",
        storyboard_frames=[img_path],
        expect_json=True,
        request_id="case_02",
    )
    assert video_400_triggered["count"] == 1
    assert client.check_model_capabilities(primary_vl).supports_video is False
    assert resp_vid.fallback_used is True
    assert "storyboard" in (resp_vid.fallback_reason or "")
    assert resp_vid.model == fallback_vl
    assert resp_vid.parsed_json == {"main_subject": "iced coffee cup", "brand_visible": True}

    # 3) Next video call skips native video probe directly without repeating 400
    _ = client.vision_complete(
        "Analyze second video ad in JSON.",
        video_url="https://example.invalid/ad2.mp4",
        storyboard_frames=[img_path],
        expect_json=True,
        request_id="case_03",
    )
    assert video_400_triggered["count"] == 1

    # 4) If neither native video nor storyboard frames can succeed, raises CapabilityError
    with pytest.raises(CapabilityError):
        client.vision_complete(
            "Analyze video without frames",
            video_url="https://example.invalid/ad.mp4",
        )


def test_token_usage_ledger_accuracy_pricing_and_thread_safety():
    pricing = {
        "model-a": ModelPricing(
            input_per_1m_usd=Decimal("1.00"),
            output_per_1m_usd=Decimal("2.00"),
        ),
        "model-b": ModelPricing(
            input_per_1m_usd=Decimal("0.50"),
            output_per_1m_usd=Decimal("1.50"),
        ),
    }
    ledger = TokenUsageLedger(pricing=pricing)

    def worker(idx: int) -> None:
        model = "model-a" if idx % 2 == 0 else "model-b"
        req_id = f"case_{idx % 5}"
        ledger.record_call(
            model=model,
            prompt_tokens=1_000,
            completion_tokens=500,
            latency_ms=100.0,
            request_id=req_id,
            retries=1 if idx % 4 == 0 else 0,
        )
        if idx == 0:
            ledger.record_error(model=model, error_type="RateLimitError", latency_ms=50.0, request_id=req_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(20)))

    summary = ledger.get_summary()
    assert summary.successful_calls == 20
    assert summary.failed_calls == 1
    assert summary.total_calls == 21
    assert summary.total_errors == 1
    assert summary.total_retries == 5
    assert summary.total_prompt_tokens == 20_000
    assert summary.total_completion_tokens == 10_000
    assert summary.total_tokens == 30_000
    assert summary.request_count == 5

    # 10 calls on model-a: 10 * (1000/1e6 * 1.00 + 500/1e6 * 2.00) = 10 * 0.002 = 0.020
    # 10 calls on model-b: 10 * (1000/1e6 * 0.50 + 500/1e6 * 1.50) = 10 * 0.00125 = 0.0125
    assert summary.by_model["model-a"].estimated_cost_usd == Decimal("0.020000")
    assert summary.by_model["model-b"].estimated_cost_usd == Decimal("0.012500")
    assert summary.total_estimated_cost_usd == Decimal("0.032500")
    assert summary.per_request_averages["total_tokens_per_request"] == 6000.0
    assert summary.per_request_averages["estimated_cost_usd_per_request"] == Decimal("0.006500")


def test_openai_sdk_initialization_passes_settings_and_zero_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, Any] = {}

    class DummyOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("src.llm.llm_client.OpenAI", DummyOpenAI)
    settings = _make_settings(
        tmp_path,
        nvidia_api_key="nvapi-valid-test-key",
        nvidia_base_url="https://custom.nim.endpoint/v1",
        llm_timeout_seconds=45,
    )
    client = NVIDIANIMClient(settings=settings)
    assert captured["api_key"] == "nvapi-valid-test-key"
    assert captured["base_url"] == "https://custom.nim.endpoint/v1"
    assert captured["timeout"] == 45.0
    assert captured["max_retries"] == 0
    assert "nvapi-valid-test-key" not in repr(client)


def test_chat_with_tools_langchain_tool_malformed_args_and_parallel_fallback(tmp_path: Path):
    @lc_tool
    def lookup_delivery_metrics(case_id: str, include_secondary: bool = True) -> str:
        """Look up delivery metrics for a marketing case."""
        return f"{case_id}:{include_secondary}"

    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])

    bad_call = SimpleNamespace(
        id="call_bad",
        type="function",
        function=SimpleNamespace(name="lookup_delivery_metrics", arguments="{not valid json"),
    )
    ok_call = SimpleNamespace(
        id="call_ok",
        type="function",
        function=SimpleNamespace(
            name="lookup_delivery_metrics",
            arguments='{"case_id": "case_01", "include_secondary": false}',
        ),
    )

    seen_kwargs: list[dict[str, Any]] = []

    def create_side_effect(**kwargs: Any) -> SimpleNamespace:
        seen_kwargs.append(kwargs)
        if "parallel_tool_calls" in kwargs:
            raise openai.BadRequestError(
                "parallel_tool_calls is not supported",
                response=_http_response(400),
                body={"error": "unsupported parallel_tool_calls"},
            )
        return _make_completion(
            content="",
            tool_calls=[bad_call, ok_call],
            prompt_tokens=80,
            completion_tokens=20,
            finish_reason="tool_calls",
        )

    mock_openai.chat.completions.create.side_effect = create_side_effect
    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)

    resp = client.chat_with_tools(
        [{"role": "user", "content": "Lookup case_01"}],
        tools=[lookup_delivery_metrics],
        parallel_tool_calls=True,
        request_id="case_01",
    )

    assert len(seen_kwargs) == 2
    assert seen_kwargs[0]["tools"][0]["function"]["name"] == "lookup_delivery_metrics"
    assert "parallel_tool_calls" not in seen_kwargs[1]
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].parse_error is not None
    assert resp.tool_calls[1].arguments == {"case_id": "case_01", "include_secondary": False}
    assert any("unparseable JSON arguments" in w for w in resp.warnings)


def test_response_format_400_fallback_caches_json_mode_rejection(tmp_path: Path):
    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])

    seen_has_rf: list[bool] = []

    def create_side_effect(**kwargs: Any) -> SimpleNamespace:
        has_rf = "response_format" in kwargs
        seen_has_rf.append(has_rf)
        if has_rf:
            raise openai.BadRequestError(
                "response_format json_object not supported by model",
                response=_http_response(400),
                body={"error": "response_format unsupported"},
            )
        return _make_completion(
            '{"case_id": "case_01", "approved": true, "confidence": 0.85}',
            prompt_tokens=60,
            completion_tokens=25,
        )

    mock_openai.chat.completions.create.side_effect = create_side_effect
    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)

    r1 = client.chat_complete(
        [{"role": "user", "content": "Evaluate"}],
        response_schema=_SampleDecisionSchema,
    )
    r2 = client.chat_complete(
        [{"role": "user", "content": "Evaluate again"}],
        response_schema=_SampleDecisionSchema,
    )

    assert r1.parsed_json == {"case_id": "case_01", "approved": True, "confidence": 0.85}
    assert r2.parsed_json == {"case_id": "case_01", "approved": True, "confidence": 0.85}
    # First call tried response_format (True -> 400 -> False); second call skipped response_format directly (False)
    assert seen_has_rf == [True, False, False]
    assert client.check_model_capabilities(settings.nvidia_main_model).supports_json_mode is False


def test_vision_complete_raw_jpeg_base64_bytes_and_missing_file(tmp_path: Path):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(200, 40, 40)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()
    jpeg_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    assert jpeg_b64.startswith("/9j/")

    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])
    captured_messages: list[Any] = []

    def create_side_effect(**kwargs: Any) -> SimpleNamespace:
        captured_messages.append(kwargs["messages"])
        return _make_completion(
            '{"subject": "red square"}',
            model=settings.nvidia_vision_model,
            prompt_tokens=100,
            completion_tokens=20,
        )

    mock_openai.chat.completions.create.side_effect = create_side_effect
    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)

    resp = client.vision_complete(
        "Analyze raw bytes and raw base64",
        images=[jpeg_bytes, jpeg_b64],
        expect_json=True,
    )
    assert resp.parsed_json == {"subject": "red square"}
    parts = captured_messages[0][-1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")

    with pytest.raises(FileNotFoundError):
        client.vision_complete("Missing file", images=[tmp_path / "does_not_exist.jpg"])


def test_retry_exhaustion_records_failed_call_and_errors(tmp_path: Path):
    settings = _make_settings(tmp_path, llm_max_retries=2)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])
    req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
    mock_openai.chat.completions.create.side_effect = openai.APIConnectionError(
        message="connection reset",
        request=req,
    )

    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)
    with pytest.raises(openai.APIConnectionError):
        client.chat_complete([{"role": "user", "content": "hello"}], request_id="case_99")

    assert mock_openai.chat.completions.create.call_count == 3  # 1 + 2 retries
    summary = client.get_usage_summary()
    assert summary.total_calls == 1
    assert summary.successful_calls == 0
    assert summary.failed_calls == 1
    assert summary.total_errors == 1
    assert summary.total_retries == 2
    assert summary.request_count == 1
    assert summary.by_model[settings.nvidia_main_model].error_types["APIConnectionError"] == 1


def test_ledger_merge_and_custom_pricing_update():
    ledger_a = TokenUsageLedger()
    ledger_b = TokenUsageLedger()

    ledger_a.set_model_pricing("custom/model-x", "2.00", "4.00")
    ledger_a.record_call(model="custom/model-x", prompt_tokens=500_000, completion_tokens=250_000, request_id="c1")
    ledger_b.record_call(model="custom/model-x", prompt_tokens=500_000, completion_tokens=0, request_id="c2")

    ledger_a.merge(ledger_b)
    merged = ledger_a.get_summary()
    assert merged.total_calls == 2
    assert merged.request_count == 2
    assert merged.total_prompt_tokens == 1_000_000
    assert merged.total_completion_tokens == 250_000
    # ledger_a: 0.5*2 + 0.25*4 = 2.00; ledger_b (fallback 0.20/1M): 0.5*0.20 = 0.10 -> total 2.100000
    assert merged.total_estimated_cost_usd == Decimal("2.100000")
    assert merged["total_input_tokens"] == 1_000_000
    assert merged["total_output_tokens"] == 250_000


def test_response_format_text_skips_json_parsing_for_chat_and_vision(tmp_path: Path):
    img_path = tmp_path / "plain.png"
    Image.new("RGB", (8, 8), color=(0, 128, 255)).save(img_path)

    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])
    mock_openai.chat.completions.create.side_effect = [
        _make_completion("Plain text summary without JSON.", model=settings.nvidia_main_model),
        _make_completion("Plain visual caption without JSON.", model=settings.nvidia_vision_model),
    ]

    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)
    chat_resp = client.chat_complete(
        [{"role": "user", "content": "Summarize"}],
        response_format="text",
    )
    assert chat_resp.content == "Plain text summary without JSON."
    assert chat_resp.parsed_json is None

    vision_resp = client.vision_complete(
        "Describe briefly",
        images=[img_path],
        response_format={"type": "text"},
    )
    assert vision_resp.content == "Plain visual caption without JSON."
    assert vision_resp.parsed_json is None


def test_exhausted_validation_does_not_inflate_ledger_calls_or_dilute_latency(tmp_path: Path):
    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])
    mock_openai.chat.completions.create.side_effect = [
        _make_completion("not valid json 1", prompt_tokens=100, completion_tokens=10),
        _make_completion("not valid json 2", prompt_tokens=120, completion_tokens=15),
    ]

    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)
    with pytest.raises(StructuredOutputError):
        client.chat_complete(
            [{"role": "user", "content": "Return decision JSON"}],
            response_schema=_SampleDecisionSchema,
            max_validation_retries=1,
            request_id="case_bad_json",
        )

    summary = client.get_usage_summary()
    model_stats = summary.by_model[settings.nvidia_main_model]
    # Exactly 2 HTTP calls were made (initial + 1 repair turn); no phantom 3rd call!
    assert summary.total_calls == 2
    assert summary.successful_calls == 2
    assert summary.failed_calls == 0
    assert model_stats.calls == 2
    assert model_stats.validation_errors == 2
    assert summary.total_validation_errors == 2
    assert summary.total_errors == 2
    assert model_stats.avg_latency_ms == pytest.approx(model_stats.total_latency_ms / 2, rel=1e-4)


def test_provider_model_alias_preserves_requested_model_for_ledger_and_repairs(tmp_path: Path):
    settings = _make_settings(tmp_path)
    mock_openai = MagicMock()
    mock_openai.models.list.return_value = SimpleNamespace(data=[])

    seen_models: list[str] = []
    seen_timeouts: list[float] = []

    def create_side_effect(**kwargs: Any) -> SimpleNamespace:
        seen_models.append(kwargs["model"])
        seen_timeouts.append(kwargs["timeout"])
        if len(seen_models) == 1:
            return _make_completion(
                '{"case_id": "case_01", "confidence": 5.0}',
                model="nvidia/nemotron-3.5-lightning-30b-a3b-snapshot-202612",
                prompt_tokens=100,
                completion_tokens=20,
            )
        return _make_completion(
            '{"case_id": "case_01", "approved": true, "confidence": 0.9}',
            model="nvidia/nemotron-3.5-lightning-30b-a3b-snapshot-202612",
            prompt_tokens=150,
            completion_tokens=30,
        )

    mock_openai.chat.completions.create.side_effect = create_side_effect
    client = NVIDIANIMClient(settings=settings, client=mock_openai, sleep_fn=lambda _: None)

    resp = client.chat_complete(
        [{"role": "user", "content": "Decide"}],
        response_schema=_SampleDecisionSchema,
        max_validation_retries=1,
        timeout_seconds=0.0,
        request_id="case_01",
    )

    assert seen_models == [settings.nvidia_main_model, settings.nvidia_main_model]
    assert seen_timeouts == [0.0, 0.0]
    assert resp.model == settings.nvidia_main_model
    assert resp.provider_model == "nvidia/nemotron-3.5-lightning-30b-a3b-snapshot-202612"

    summary = client.get_usage_summary()
    assert list(summary.by_model.keys()) == [settings.nvidia_main_model]
    assert summary.by_model[settings.nvidia_main_model].pricing_known is True
