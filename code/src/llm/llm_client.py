"""NVIDIA NIM LLM client (OpenAI SDK), capability routing, JSON recovery, and token/cost ledger."""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
import threading
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import openai
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import Settings, get_settings
from src.llm.retry_handler import RetryConfig, redact_secrets, run_with_nim_retry

logger = logging.getLogger(__name__)

_COST_QUANT = Decimal("0.000001")
_ONE_MILLION = Decimal("1000000")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "your_nvidia_api_key_here",
        "<your-api-key>",
        "your-api-key",
        "changeme",
        "replace_me",
    }
)


class LLMClientError(RuntimeError):
    """Base error raised by the NVIDIA NIM LLM client."""


class MissingAPIKeyError(LLMClientError):
    """Raised when NVIDIA_API_KEY is missing, blank, or unconfigured."""


class CapabilityError(LLMClientError):
    """Raised when no configured model satisfies a requested modality or capability."""


class StructuredOutputError(LLMClientError):
    """Raised when LLM output cannot be parsed/validated against the requested JSON schema."""


def _validate_api_key(api_key: str | None) -> str:
    cleaned = (api_key or "").strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_API_KEYS:
        raise MissingAPIKeyError(
            "NVIDIA_API_KEY is missing or unconfigured. Set NVIDIA_API_KEY in .env or environment."
        )
    return cleaned


def _to_decimal_rate(value: Decimal | float | int | str, field_name: str) -> Decimal:
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception as exc:  # pragma: no cover - defensive conversion
        raise ValueError(f"Invalid Decimal rate for {field_name}: {value!r}") from exc
    if dec < Decimal("0"):
        raise ValueError(f"{field_name} cannot be negative: {dec}")
    return dec


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing configuration for a model."""

    model_config = ConfigDict(frozen=True)

    input_per_1m_usd: Decimal = Field(ge=Decimal("0"))
    output_per_1m_usd: Decimal = Field(ge=Decimal("0"))


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "nvidia/nemotron-3.5-lightning-30b-a3b": ModelPricing(
        input_per_1m_usd=Decimal("0.15"),
        output_per_1m_usd=Decimal("0.60"),
    ),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": ModelPricing(
        input_per_1m_usd=Decimal("0.60"),
        output_per_1m_usd=Decimal("2.40"),
    ),
    "nvidia/nemotron-ocr-v2": ModelPricing(
        input_per_1m_usd=Decimal("0.10"),
        output_per_1m_usd=Decimal("0.10"),
    ),
    "baidu/paddleocr": ModelPricing(
        input_per_1m_usd=Decimal("0.05"),
        output_per_1m_usd=Decimal("0.05"),
    ),
    "nvidia/parakeet-tdt-0.6b-v3": ModelPricing(
        input_per_1m_usd=Decimal("0.10"),
        output_per_1m_usd=Decimal("0.10"),
    ),
    # Reference tier estimates for multi-model benchmarking
    "thinkingmachines/inkling-2-mini": ModelPricing(
        input_per_1m_usd=Decimal("0.05"),
        output_per_1m_usd=Decimal("0.20"),
    ),
    "thinkingmachines/inkling-2-small": ModelPricing(
        input_per_1m_usd=Decimal("0.08"),
        output_per_1m_usd=Decimal("0.30"),
    ),
    "minimaxai/minimax-m3.1-flash": ModelPricing(
        input_per_1m_usd=Decimal("0.10"),
        output_per_1m_usd=Decimal("0.40"),
    ),
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": ModelPricing(
        input_per_1m_usd=Decimal("0.15"),
        output_per_1m_usd=Decimal("0.60"),
    ),
    "nvidia/nemotron-3-ultra-550b-a55b": ModelPricing(
        input_per_1m_usd=Decimal("1.20"),
        output_per_1m_usd=Decimal("4.80"),
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        input_per_1m_usd=Decimal("0.075"),
        output_per_1m_usd=Decimal("0.30"),
    ),
    "gemini-3.1-flash-lite": ModelPricing(
        input_per_1m_usd=Decimal("0.075"),
        output_per_1m_usd=Decimal("0.30"),
    ),
    "gemini-3-flash-preview": ModelPricing(
        input_per_1m_usd=Decimal("0.15"),
        output_per_1m_usd=Decimal("0.60"),
    ),
    "gemini-3.8-flash": ModelPricing(
        input_per_1m_usd=Decimal("0.15"),
        output_per_1m_usd=Decimal("0.60"),
    ),
    "gemini-4-hydrogen": ModelPricing(
        input_per_1m_usd=Decimal("0.30"),
        output_per_1m_usd=Decimal("1.20"),
    ),
}

DEFAULT_FALLBACK_PRICING = ModelPricing(
    input_per_1m_usd=Decimal("0.20"),
    output_per_1m_usd=Decimal("0.60"),
)


class ModelUsageStats(BaseModel):
    """Aggregated token, call, latency, error, and cost metrics for one model."""

    model: str
    calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    retries: int = 0
    errors: int = 0
    validation_errors: int = 0
    error_types: dict[str, int] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    estimated_cost_usd: Decimal = Decimal("0.000000")
    pricing_input_per_1m_usd: Decimal = Decimal("0")
    pricing_output_per_1m_usd: Decimal = Decimal("0")
    pricing_known: bool = True

    @property
    def input_tokens(self) -> int:
        return self.prompt_tokens

    @property
    def output_tokens(self) -> int:
        return self.completion_tokens


class UsageSummary(BaseModel):
    """Run-level usage summary and per-request averages for reporting."""

    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    total_retries: int = 0
    total_errors: int = 0
    total_validation_errors: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    total_estimated_cost_usd: Decimal = Decimal("0.000000")
    request_count: int = 0
    per_request_averages: dict[str, float | Decimal] = Field(default_factory=dict)
    by_model: dict[str, ModelUsageStats] = Field(default_factory=dict)

    @property
    def total_input_tokens(self) -> int:
        return self.total_prompt_tokens

    @property
    def total_output_tokens(self) -> int:
        return self.total_completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="python")

    def __getitem__(self, key: str) -> Any:
        if key == "total_input_tokens":
            return self.total_prompt_tokens
        if key == "total_output_tokens":
            return self.total_completion_tokens
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


class _MutableModelBucket:
    """Internal mutable accumulator protected by TokenUsageLedger._lock."""

    def __init__(self, pricing: ModelPricing, pricing_known: bool) -> None:
        self.calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.retries = 0
        self.errors = 0
        self.validation_errors = 0
        self.error_types: dict[str, int] = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_input_tokens = 0
        self.reasoning_tokens = 0
        self.total_latency_ms = 0.0
        self.estimated_cost_usd = Decimal("0.000000")
        self.pricing = pricing
        self.pricing_known = pricing_known


class TokenUsageLedger:
    """Thread-safe accumulator for per-model tokens, latency, retries, errors, and USD cost."""

    def __init__(
        self,
        *,
        pricing: Mapping[str, ModelPricing | tuple[Any, Any]] | None = None,
        default_pricing: ModelPricing | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._pricing: dict[str, ModelPricing] = dict(DEFAULT_MODEL_PRICING)
        if pricing:
            for model_id, rate in pricing.items():
                if isinstance(rate, ModelPricing):
                    self._pricing[model_id] = rate
                else:
                    self._pricing[model_id] = ModelPricing(
                        input_per_1m_usd=_to_decimal_rate(rate[0], "input_per_1m_usd"),
                        output_per_1m_usd=_to_decimal_rate(rate[1], "output_per_1m_usd"),
                    )
        self._default_pricing = default_pricing or DEFAULT_FALLBACK_PRICING
        self._buckets: dict[str, _MutableModelBucket] = {}
        self._request_ids: set[str] = set()

    def set_model_pricing(
        self,
        model: str,
        input_per_1m_usd: Decimal | float | int | str,
        output_per_1m_usd: Decimal | float | int | str,
    ) -> None:
        """Configure or update per-1M token pricing for a model."""
        rate = ModelPricing(
            input_per_1m_usd=_to_decimal_rate(input_per_1m_usd, "input_per_1m_usd"),
            output_per_1m_usd=_to_decimal_rate(output_per_1m_usd, "output_per_1m_usd"),
        )
        with self._lock:
            self._pricing[model] = rate
            if model in self._buckets:
                self._buckets[model].pricing = rate
                self._buckets[model].pricing_known = True

    def _resolve_pricing(self, model: str) -> tuple[ModelPricing, bool]:
        if model in self._pricing:
            return self._pricing[model], True
        return self._default_pricing, False

    def _get_or_create_bucket(self, model: str) -> _MutableModelBucket:
        bucket = self._buckets.get(model)
        if bucket is None:
            pricing, known = self._resolve_pricing(model)
            bucket = _MutableModelBucket(pricing=pricing, pricing_known=known)
            self._buckets[model] = bucket
        return bucket

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> Decimal:
        """Compute exact Decimal USD cost for prompt + completion token counts."""
        with self._lock:
            pricing, _ = self._resolve_pricing(model)
        in_tok = max(0, int(prompt_tokens))
        out_tok = max(0, int(completion_tokens))
        raw_cost = (
            (Decimal(in_tok) / _ONE_MILLION) * pricing.input_per_1m_usd
            + (Decimal(out_tok) / _ONE_MILLION) * pricing.output_per_1m_usd
        )
        return raw_cost.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)

    def record_call(
        self,
        *,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_input_tokens: int = 0,
        reasoning_tokens: int = 0,
        latency_ms: float = 0.0,
        request_id: str | None = None,
        retries: int = 0,
        cost_usd: Decimal | None = None,
    ) -> Decimal:
        """Record a completed LLM/API call and return its estimated USD cost."""
        in_tok = max(0, int(prompt_tokens))
        out_tok = max(0, int(completion_tokens))
        cached_tok = max(0, int(cached_input_tokens))
        reason_tok = max(0, int(reasoning_tokens))
        retry_count = max(0, int(retries))
        elapsed_ms = max(0.0, float(latency_ms))

        with self._lock:
            bucket = self._get_or_create_bucket(model)
            call_cost = (
                cost_usd.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
                if cost_usd is not None
                else self.estimate_cost(model, in_tok, out_tok)
            )
            bucket.calls += 1
            bucket.successful_calls += 1
            bucket.retries += retry_count
            bucket.prompt_tokens += in_tok
            bucket.completion_tokens += out_tok
            bucket.cached_input_tokens += cached_tok
            bucket.reasoning_tokens += reason_tok
            bucket.total_latency_ms += elapsed_ms
            bucket.estimated_cost_usd = (bucket.estimated_cost_usd + call_cost).quantize(
                _COST_QUANT, rounding=ROUND_HALF_UP
            )
            if request_id:
                self._request_ids.add(request_id)
            return call_cost

    def record_error(
        self,
        *,
        model: str,
        error_type: str,
        latency_ms: float = 0.0,
        request_id: str | None = None,
        retries: int = 0,
        transient: bool = False,
        count_as_call: bool = True,
        is_validation_error: bool = False,
    ) -> None:
        """Record an API or post-response validation error event for a model."""
        elapsed_ms = max(0.0, float(latency_ms))
        retry_count = max(0, int(retries))
        with self._lock:
            bucket = self._get_or_create_bucket(model)
            bucket.errors += 1
            if is_validation_error:
                bucket.validation_errors += 1
            bucket.error_types[error_type] = bucket.error_types.get(error_type, 0) + 1
            bucket.retries += retry_count
            bucket.total_latency_ms += elapsed_ms
            if not transient and count_as_call:
                bucket.calls += 1
                bucket.failed_calls += 1
            if request_id:
                self._request_ids.add(request_id)

    def record_validation_error(
        self,
        *,
        model: str,
        error_type: str,
        request_id: str | None = None,
    ) -> None:
        """Record a post-response JSON/schema validation failure without adding a phantom call."""
        self.record_error(
            model=model,
            error_type=error_type,
            latency_ms=0.0,
            request_id=request_id,
            retries=0,
            transient=False,
            count_as_call=False,
            is_validation_error=True,
        )

    def merge(self, other: TokenUsageLedger) -> None:
        """Merge usage metrics from another ledger into this ledger without lock nesting."""
        if other is self:
            return
        summary = other.get_summary()
        with other._lock:
            other_request_ids = set(other._request_ids)
        with self._lock:
            for model_id, stats in summary.by_model.items():
                bucket = self._get_or_create_bucket(model_id)
                bucket.calls += stats.calls
                bucket.successful_calls += stats.successful_calls
                bucket.failed_calls += stats.failed_calls
                bucket.retries += stats.retries
                bucket.errors += stats.errors
                bucket.validation_errors += stats.validation_errors
                for err_name, err_cnt in stats.error_types.items():
                    bucket.error_types[err_name] = bucket.error_types.get(err_name, 0) + err_cnt
                bucket.prompt_tokens += stats.prompt_tokens
                bucket.completion_tokens += stats.completion_tokens
                bucket.cached_input_tokens += stats.cached_input_tokens
                bucket.reasoning_tokens += stats.reasoning_tokens
                bucket.total_latency_ms += stats.total_latency_ms
                bucket.estimated_cost_usd = (
                    bucket.estimated_cost_usd + stats.estimated_cost_usd
                ).quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
            self._request_ids.update(other_request_ids)

    def reset(self) -> None:
        """Clear all recorded call and error statistics while preserving configured pricing."""
        with self._lock:
            self._buckets.clear()
            self._request_ids.clear()

    def get_summary(self, *, request_count: int | None = None) -> UsageSummary:
        """Build an immutable UsageSummary snapshot including per-model and per-request stats."""
        with self._lock:
            by_model: dict[str, ModelUsageStats] = {}
            total_calls = 0
            successful_calls = 0
            failed_calls = 0
            total_retries = 0
            total_errors = 0
            total_validation_errors = 0
            total_prompt = 0
            total_completion = 0
            total_cached_input = 0
            total_reasoning = 0
            total_latency = 0.0
            total_cost = Decimal("0.000000")

            for model_id, bucket in sorted(self._buckets.items()):
                tot_tok = bucket.prompt_tokens + bucket.completion_tokens
                avg_lat = bucket.total_latency_ms / bucket.calls if bucket.calls > 0 else 0.0
                stats = ModelUsageStats(
                    model=model_id,
                    calls=bucket.calls,
                    successful_calls=bucket.successful_calls,
                    failed_calls=bucket.failed_calls,
                    retries=bucket.retries,
                    errors=bucket.errors,
                    validation_errors=bucket.validation_errors,
                    error_types=dict(bucket.error_types),
                    prompt_tokens=bucket.prompt_tokens,
                    completion_tokens=bucket.completion_tokens,
                    cached_input_tokens=bucket.cached_input_tokens,
                    reasoning_tokens=bucket.reasoning_tokens,
                    total_tokens=tot_tok,
                    total_latency_ms=round(bucket.total_latency_ms, 3),
                    avg_latency_ms=round(avg_lat, 3),
                    estimated_cost_usd=bucket.estimated_cost_usd,
                    pricing_input_per_1m_usd=bucket.pricing.input_per_1m_usd,
                    pricing_output_per_1m_usd=bucket.pricing.output_per_1m_usd,
                    pricing_known=bucket.pricing_known,
                )
                by_model[model_id] = stats
                total_calls += stats.calls
                successful_calls += stats.successful_calls
                failed_calls += stats.failed_calls
                total_retries += stats.retries
                total_errors += stats.errors
                total_validation_errors += stats.validation_errors
                total_prompt += stats.prompt_tokens
                total_completion += stats.completion_tokens
                total_cached_input += stats.cached_input_tokens
                total_reasoning += stats.reasoning_tokens
                total_latency += bucket.total_latency_ms
                total_cost = (total_cost + stats.estimated_cost_usd).quantize(
                    _COST_QUANT, rounding=ROUND_HALF_UP
                )

            total_tokens = total_prompt + total_completion
            avg_latency_ms = round(total_latency / total_calls, 3) if total_calls > 0 else 0.0
            eff_req_count = (
                max(0, int(request_count))
                if request_count is not None
                else len(self._request_ids)
            )
            if eff_req_count > 0:
                divisor = Decimal(eff_req_count)
                per_request_averages: dict[str, float | Decimal] = {
                    "calls_per_request": round(total_calls / eff_req_count, 4),
                    "input_tokens_per_request": round(total_prompt / eff_req_count, 2),
                    "output_tokens_per_request": round(total_completion / eff_req_count, 2),
                    "total_tokens_per_request": round(total_tokens / eff_req_count, 2),
                    "latency_ms_per_request": round(total_latency / eff_req_count, 3),
                    "estimated_cost_usd_per_request": (total_cost / divisor).quantize(
                        _COST_QUANT, rounding=ROUND_HALF_UP
                    ),
                }
            else:
                per_request_averages = {
                    "calls_per_request": 0.0,
                    "input_tokens_per_request": 0.0,
                    "output_tokens_per_request": 0.0,
                    "total_tokens_per_request": 0.0,
                    "latency_ms_per_request": 0.0,
                    "estimated_cost_usd_per_request": Decimal("0.000000"),
                }

            return UsageSummary(
                total_calls=total_calls,
                successful_calls=successful_calls,
                failed_calls=failed_calls,
                total_retries=total_retries,
                total_errors=total_errors,
                total_validation_errors=total_validation_errors,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                total_cached_input_tokens=total_cached_input,
                total_reasoning_tokens=total_reasoning,
                total_tokens=total_tokens,
                total_latency_ms=round(total_latency, 3),
                avg_latency_ms=avg_latency_ms,
                total_estimated_cost_usd=total_cost,
                request_count=eff_req_count,
                per_request_averages=per_request_averages,
                by_model=by_model,
            )


class ToolCallRecord(BaseModel):
    """Structured tool call returned by chat_with_tools."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None
    extra_content: dict[str, Any] | None = None

    @property
    def args(self) -> dict[str, Any]:
        return self.arguments

    def __getitem__(self, key: str) -> Any:
        if key == "args":
            return self.arguments
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


class LLMResponse(BaseModel):
    """Normalized response returned by NVIDIANIMClient completion methods."""

    content: str = ""
    parsed_json: dict[str, Any] | list[Any] | None = None
    parsed_model: Any | None = Field(default=None, exclude=True)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    model: str
    provider_model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Decimal = Decimal("0.000000")
    finish_reason: str | None = None
    latency_ms: float = 0.0
    raw_response_id: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    retries: int = 0
    warnings: list[str] = Field(default_factory=list)


class ModelCapabilities(BaseModel):
    """Verified or configured model capability flags."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    available: bool = True
    supports_text: bool = True
    supports_tools: bool = True
    supports_json_mode: bool = True
    supports_image: bool = False
    supports_video: bool = False
    known_capabilities: bool = False
    max_images_per_request: int | None = None
    source: Literal["models_api", "registry", "runtime_fallback", "unknown"] = "unknown"
    details: dict[str, Any] = Field(default_factory=dict)


DEFAULT_CAPABILITY_REGISTRY: dict[str, ModelCapabilities] = {
    "nvidia/nemotron-3.5-lightning-30b-a3b": ModelCapabilities(
        model_id="nvidia/nemotron-3.5-lightning-30b-a3b",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=False,
        supports_video=False,
        known_capabilities=True,
        source="registry",
    ),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": ModelCapabilities(
        model_id="nvidia/nemotron-3.5-super-vl-120b-a12b",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=True,
        supports_video=False,
        known_capabilities=True,
        max_images_per_request=8,
        source="registry",
    ),
    "gemini-3.5-flash-lite": ModelCapabilities(
        model_id="gemini-3.5-flash-lite",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=True,
        supports_video=False,
        known_capabilities=True,
        max_images_per_request=16,
        source="registry",
    ),
    "gemini-3.1-flash-lite": ModelCapabilities(
        model_id="gemini-3.1-flash-lite",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=True,
        supports_video=False,
        known_capabilities=True,
        max_images_per_request=16,
        source="registry",
    ),
    "gemini-3-flash-preview": ModelCapabilities(
        model_id="gemini-3-flash-preview",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=True,
        supports_video=False,
        known_capabilities=True,
        max_images_per_request=16,
        source="registry",
    ),
    "gemini-3.8-flash": ModelCapabilities(
        model_id="gemini-3.8-flash",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=True,
        supports_video=False,
        known_capabilities=True,
        max_images_per_request=16,
        source="registry",
    ),
    "gemini-4-hydrogen": ModelCapabilities(
        model_id="gemini-4-hydrogen",
        available=True,
        supports_text=True,
        supports_tools=True,
        supports_json_mode=True,
        supports_image=True,
        supports_video=False,
        known_capabilities=True,
        max_images_per_request=16,
        source="registry",
    ),
}


def _is_gemini_model(model_id: str) -> bool:
    lowered = model_id.strip().lower()
    return lowered.startswith(("gemini-", "gemma-", "models/gemini-", "models/gemma-"))


def _scan_balanced_json_candidates(text: str) -> list[str]:
    """Scan text for balanced top-level JSON objects/arrays while respecting string escapes."""
    candidates: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch not in "{[":
            i += 1
            continue
        open_ch = ch
        close_ch = "}" if open_ch == "{" else "]"
        depth = 0
        in_string = False
        escaped = False
        start = i
        j = i
        while j < n:
            curr = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif curr == "\\":
                    escaped = True
                elif curr == '"':
                    in_string = False
            else:
                if curr == '"':
                    in_string = True
                elif curr == open_ch:
                    depth += 1
                elif curr == close_ch:
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start : j + 1])
                        i = j + 1
                        break
            j += 1
        else:
            i += 1
    return candidates


def _try_parse_json_candidate(raw_candidate: str) -> dict[str, Any] | list[Any] | None:
    stripped = raw_candidate.strip()
    if not stripped:
        return None
    for variant in (stripped, _TRAILING_COMMA_RE.sub(r"\1", stripped)):
        try:
            loaded = json.loads(variant)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, (dict, list)):
            return loaded
    return None


def extract_json_from_text(text: str) -> dict[str, Any] | list[Any]:
    """Extract and parse a JSON object/array from raw, fenced, or prose-wrapped LLM output."""
    if not isinstance(text, str) or not text.strip():
        raise StructuredOutputError("LLM returned empty response where structured JSON was expected.")

    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if not cleaned:
        raise StructuredOutputError("LLM response contained only reasoning tags with no JSON payload.")

    direct = _try_parse_json_candidate(cleaned)
    if direct is not None:
        return direct

    for match in _FENCE_BLOCK_RE.finditer(cleaned):
        fenced_parsed = _try_parse_json_candidate(match.group(1))
        if fenced_parsed is not None:
            return fenced_parsed

    for candidate in _scan_balanced_json_candidates(cleaned):
        parsed = _try_parse_json_candidate(candidate)
        if parsed is not None:
            return parsed

    preview = redact_secrets(cleaned[:240]).replace("\n", " ")
    raise StructuredOutputError(f"Could not extract valid JSON object/array from LLM output: {preview!r}")


def _guess_image_mime(raw: bytes, suffix: str = "") -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    guessed, _ = mimetypes.guess_type(f"file{suffix}")
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"


_BASE64_TOKEN_RE = re.compile(r"^[A-Za-z0-9+/=\r\n]+$")


def _looks_like_raw_base64_image(text: str) -> str | None:
    """Return MIME type if text looks like raw base64-encoded image bytes, else None."""
    compact = "".join(text.split())
    if len(compact) < 32 or not _BASE64_TOKEN_RE.match(compact):
        return None
    if compact.startswith("/9j/"):
        return "image/jpeg"
    if compact.startswith("iVBORw0KGgo"):
        return "image/png"
    if compact.startswith("UklGR"):
        return "image/webp"
    if compact.startswith(("R0lGODdh", "R0lGODlh")):
        return "image/gif"
    try:
        decoded = base64.b64decode(compact, validate=True)
    except Exception:
        return None
    if decoded.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")) or (
        decoded.startswith(b"RIFF") and decoded[8:12] == b"WEBP"
    ):
        return _guess_image_mime(decoded)
    return None


def _safe_is_file(text: str) -> Path | None:
    if len(text) > 4096:
        return None
    candidate = Path(text)
    try:
        return candidate if candidate.is_file() else None
    except OSError:
        return None


def _encode_image_part(item: str | Path | bytes | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(item, Mapping):
        if item.get("type") == "image_url" and isinstance(item.get("image_url"), Mapping):
            return {"type": "image_url", "image_url": dict(item["image_url"])}
        if "url" in item:
            img_obj: dict[str, Any] = {"url": str(item["url"])}
            if "detail" in item:
                img_obj["detail"] = item["detail"]
            return {"type": "image_url", "image_url": img_obj}
        raise ValueError(f"Unsupported image mapping structure: {list(item.keys())}")

    if isinstance(item, Path):
        if not item.is_file():
            raise FileNotFoundError(f"Image file not found: {item}")
        raw_bytes = item.read_bytes()
        mime = _guess_image_mime(raw_bytes, item.suffix.lower())
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    if isinstance(item, (bytes, bytearray)):
        raw_bytes = bytes(item)
        mime = _guess_image_mime(raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    if isinstance(item, str):
        text = item.strip()
        if text.startswith(("data:", "http://", "https://")):
            return {"type": "image_url", "image_url": {"url": text}}
        file_candidate = _safe_is_file(text)
        if file_candidate is not None:
            return _encode_image_part(file_candidate)
        b64_mime = _looks_like_raw_base64_image(text)
        if b64_mime is not None:
            compact = "".join(text.split())
            return {"type": "image_url", "image_url": {"url": f"data:{b64_mime};base64,{compact}"}}
        if (
            "/" in text
            or "\\" in text
            or Path(text).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
        ):
            raise FileNotFoundError(f"Image file not found: {text}")
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{text}"}}

    raise TypeError(f"Unsupported image input type: {type(item).__name__}")


def _encode_video_part(video_url: str | Path) -> dict[str, Any]:
    if isinstance(video_url, Path):
        if not video_url.is_file():
            raise FileNotFoundError(f"Video file not found: {video_url}")
        raw_bytes = video_url.read_bytes()
        mime, _ = mimetypes.guess_type(video_url.name)
        mime_type = mime if (mime and mime.startswith("video/")) else "video/mp4"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {"type": "video_url", "video_url": {"url": f"data:{mime_type};base64,{b64}"}}

    text = str(video_url).strip()
    if text.startswith(("data:", "http://", "https://")):
        return {"type": "video_url", "video_url": {"url": text}}
    file_candidate = _safe_is_file(text)
    if file_candidate is not None:
        return _encode_video_part(file_candidate)
    raise FileNotFoundError(f"Video file not found: {text}")


def _convert_tool_definition(tool: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(tool, Mapping):
        return dict(tool)
    try:
        from langchain_core.utils.function_calling import convert_to_openai_tool

        converted = convert_to_openai_tool(tool)
        if isinstance(converted, dict):
            return converted
    except Exception as exc:
        raise TypeError(f"Unable to convert tool definition {tool!r} to OpenAI schema: {exc}") from exc
    raise TypeError(f"Unsupported tool definition type: {type(tool).__name__}")


def _safe_str(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def _extract_usage_detail_int(usage: Any, parent_key: str, child_key: str) -> int:
    if usage is None:
        return 0
    details = (
        usage.get(parent_key)
        if isinstance(usage, Mapping)
        else getattr(usage, parent_key, None)
    )
    if details is None:
        return 0
    raw = details.get(child_key) if isinstance(details, Mapping) else getattr(details, child_key, None)
    return max(0, _safe_int(raw, 0))


def _extract_content_text(message: Any) -> str:
    raw_content = getattr(message, "content", None)
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(getattr(item, "text", None), str):
                parts.append(item.text)
        return "\n".join(parts)
    return ""


def _parse_tool_calls(message: Any) -> tuple[list[ToolCallRecord], list[str]]:
    raw_calls = getattr(message, "tool_calls", None)
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        return [], []

    parsed: list[ToolCallRecord] = []
    warnings: list[str] = []
    for idx, call in enumerate(raw_calls):
        fn = getattr(call, "function", None)
        if fn is None and isinstance(call, Mapping):
            fn = call.get("function")

        call_id = _safe_str(
            getattr(call, "id", None) if not isinstance(call, Mapping) else call.get("id"),
            f"call_{idx}",
        )
        raw_name = (
            getattr(fn, "name", None)
            if fn is not None and not isinstance(fn, Mapping)
            else (fn.get("name") if isinstance(fn, Mapping) else None)
        )
        if raw_name is None and isinstance(call, Mapping):
            raw_name = call.get("name")
        name = _safe_str(raw_name)

        raw_args = (
            getattr(fn, "arguments", None)
            if fn is not None and not isinstance(fn, Mapping)
            else (fn.get("arguments") if isinstance(fn, Mapping) else None)
        )
        if raw_args is None and isinstance(call, Mapping):
            raw_args = call.get("arguments", call.get("args"))

        parse_error: str | None = None
        args_dict: dict[str, Any] = {}
        raw_args_str = ""
        if isinstance(raw_args, Mapping):
            args_dict = dict(raw_args)
            raw_args_str = json.dumps(args_dict)
        elif isinstance(raw_args, str):
            raw_args_str = raw_args
            if raw_args.strip():
                try:
                    loaded = extract_json_from_text(raw_args)
                    if isinstance(loaded, dict):
                        args_dict = loaded
                    else:
                        parse_error = "Tool arguments JSON was not an object."
                        warnings.append(f"Tool '{name}' returned non-object JSON arguments.")
                except StructuredOutputError as exc:
                    parse_error = str(exc)
                    warnings.append(f"Tool '{name}' returned unparseable JSON arguments.")

        extra_content: dict[str, Any] | None = None
        if isinstance(call, Mapping):
            raw_extra = call.get("extra_content")
            if isinstance(raw_extra, Mapping):
                extra_content = dict(raw_extra)
        else:
            raw_extra = getattr(call, "extra_content", None)
            if not isinstance(raw_extra, Mapping):
                model_extra = getattr(call, "model_extra", None)
                if isinstance(model_extra, Mapping):
                    raw_extra = model_extra.get("extra_content")
            if not isinstance(raw_extra, Mapping) and hasattr(call, "model_dump"):
                dumped = call.model_dump()
                if isinstance(dumped, Mapping):
                    raw_extra = dumped.get("extra_content")
            if isinstance(raw_extra, Mapping):
                extra_content = dict(raw_extra)

        parsed.append(
            ToolCallRecord(
                id=call_id,
                name=name,
                arguments=args_dict,
                raw_arguments=raw_args_str,
                parse_error=parse_error,
                extra_content=extra_content,
            )
        )
    return parsed, warnings


def _is_response_format_rejection(exc: BaseException) -> bool:
    if not isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return False
    msg = str(exc).lower()
    return any(tok in msg for tok in ("response_format", "json_object", "json_schema"))


def _is_parameter_rejection(exc: BaseException, param_name: str) -> bool:
    if not isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return False
    return param_name.lower() in str(exc).lower()


def _is_modality_or_model_rejection(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (openai.BadRequestError, openai.NotFoundError, openai.UnprocessableEntityError),
    )


class NVIDIANIMClient:
    """OpenAI SDK client configured for NVIDIA NIM endpoints with retries and telemetry."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: OpenAI | Any | None = None,
        ledger: TokenUsageLedger | None = None,
        capability_registry: Mapping[str, ModelCapabilities] | None = None,
        fallback_vision_models: Sequence[str] | None = None,
        fallback_chat_models: Sequence[str] | None = None,
        retry_config: RetryConfig | None = None,
        models_cache_ttl_seconds: float = 300.0,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ledger = ledger or TokenUsageLedger()
        self._api_key = self.settings.nvidia_api_key.strip()
        self._gemini_api_key = self.settings.gemini_api_key.strip()
        self._sleep_fn = sleep_fn
        self._retry_config = retry_config or RetryConfig(max_retries=self.settings.llm_max_retries)
        self._has_injected_client = client is not None
        self._gemini_client: Any | None = None

        if client is None:
            has_nim = bool(self._api_key) and self._api_key.lower() not in _PLACEHOLDER_API_KEYS
            has_gem = bool(self._gemini_api_key) and self._gemini_api_key.lower() not in _PLACEHOLDER_API_KEYS
            needs_nim_for_primary = not _is_gemini_model(self.settings.nvidia_main_model)
            if (needs_nim_for_primary and not has_nim) or (not has_nim and not has_gem):
                _validate_api_key(self._api_key)
            self._client: Any = (
                OpenAI(
                    api_key=self._api_key,
                    base_url=self.settings.nvidia_base_url,
                    timeout=float(self.settings.llm_timeout_seconds),
                    max_retries=0,
                )
                if has_nim
                else None
            )
        else:
            self._client = client

        self._capability_lock = threading.RLock()
        self._capability_registry: dict[str, ModelCapabilities] = dict(DEFAULT_CAPABILITY_REGISTRY)
        if capability_registry:
            self._capability_registry.update(capability_registry)
        self._fallback_vision_models = list(fallback_vision_models or ())
        self._fallback_chat_models = list(fallback_chat_models or ())
        self._models_cache: dict[str, dict[str, Any]] | None = None
        self._models_cache_fetched_at: float | None = None
        self._models_cache_ttl_seconds = max(0.0, float(models_cache_ttl_seconds))
        self._runtime_unsupported: dict[str, set[str]] = {}

    def __repr__(self) -> str:
        return (
            f"NVIDIANIMClient(base_url={self.settings.nvidia_base_url!r}, "
            f"main_model={self.settings.nvidia_main_model!r}, "
            f"vision_model={self.settings.nvidia_vision_model!r})"
        )

    def _secrets(self) -> tuple[str, ...]:
        extra = getattr(self.settings, "gemini_api_keys", ()) or ()
        return tuple(
            dict.fromkeys(
                s.strip()
                for s in (self._api_key, self._gemini_api_key, *extra)
                if isinstance(s, str) and s.strip()
            )
        )

    def _client_for_model(self, model_id: str) -> Any:
        if self._has_injected_client:
            return self._client
        if _is_gemini_model(model_id):
            key = _validate_api_key(self._gemini_api_key)
            with self._capability_lock:
                if self._gemini_client is None:
                    self._gemini_client = OpenAI(
                        api_key=key,
                        base_url=self.settings.gemini_base_url,
                        timeout=float(self.settings.llm_timeout_seconds),
                        max_retries=0,
                    )
                return self._gemini_client
        if self._client is None:
            _validate_api_key(self._api_key)
        return self._client

    def _mark_runtime_unsupported(self, model_id: str, capability: str) -> None:
        with self._capability_lock:
            self._runtime_unsupported.setdefault(model_id, set()).add(capability)

    def _get_models_catalog(self, *, force_refresh: bool = False) -> dict[str, dict[str, Any]] | None:
        with self._capability_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._models_cache is not None
                and self._models_cache_fetched_at is not None
                and (now - self._models_cache_fetched_at) < self._models_cache_ttl_seconds
            ):
                return self._models_cache

        try:
            response = run_with_nim_retry(
                self._client.models.list,
                config=self._retry_config,
                sleep_fn=self._sleep_fn,
                secrets=self._secrets(),
            )
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to query /models capability catalog; continuing with registry/fallbacks: %s",
                redact_secrets(str(exc), secrets=self._secrets()),
            )
            with self._capability_lock:
                return self._models_cache

        raw_items = getattr(response, "data", None)
        catalog: dict[str, dict[str, Any]] = {}
        if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
            for item in raw_items:
                if isinstance(item, Mapping):
                    info = dict(item)
                elif hasattr(item, "model_dump"):
                    info = dict(item.model_dump())
                elif hasattr(item, "__dict__"):
                    info = dict(vars(item))
                else:
                    info = {}
                model_id = info.get("id") or getattr(item, "id", None)
                if isinstance(model_id, str) and model_id.strip():
                    catalog[model_id.strip()] = info

        with self._capability_lock:
            self._models_cache = catalog
            self._models_cache_fetched_at = time.monotonic()
            return catalog

    @staticmethod
    def _extract_modalities_from_api_meta(meta: Mapping[str, Any]) -> set[str] | None:
        for key in ("modalities", "input_modalities", "supported_modalities"):
            val = meta.get(key)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                return {str(v).strip().lower() for v in val if str(v).strip()}
        caps = meta.get("capabilities")
        if isinstance(caps, Mapping):
            mods = caps.get("modalities") or caps.get("input_modalities")
            if isinstance(mods, Sequence) and not isinstance(mods, (str, bytes)):
                return {str(v).strip().lower() for v in mods if str(v).strip()}
        return None

    def check_model_capabilities(
        self,
        model_id: str,
        *,
        force_refresh: bool = False,
    ) -> ModelCapabilities:
        """Return verified capabilities using cached /models data and explicit registries.

        Never infers image or video support from model name substrings alone.
        """
        with self._capability_lock:
            registry_entry = self._capability_registry.get(model_id)
            runtime_rejected = set(self._runtime_unsupported.get(model_id, set()))

        if not self._has_injected_client and _is_gemini_model(model_id):
            is_vision = registry_entry.supports_image if registry_entry else True
            is_video = registry_entry.supports_video if registry_entry else False
            return ModelCapabilities(
                model_id=model_id,
                available=True,
                supports_text=True,
                supports_tools=True,
                supports_json_mode=True,
                supports_image=("image" not in runtime_rejected) and is_vision,
                supports_video=("video" not in runtime_rejected) and is_video,
                known_capabilities=True,
                max_images_per_request=registry_entry.max_images_per_request if registry_entry else 16,
                source="registry",
                details={"provider": "google_gemini_openai"},
            )

        catalog = self._get_models_catalog(force_refresh=force_refresh)

        api_meta: dict[str, Any] | None = None
        if catalog:
            api_meta = catalog.get(model_id)
            available = api_meta is not None
        elif registry_entry is not None:
            available = registry_entry.available
        else:
            available = True

        supports_text = registry_entry.supports_text if registry_entry else True
        supports_tools = registry_entry.supports_tools if registry_entry else True
        supports_json_mode = registry_entry.supports_json_mode if registry_entry else True
        supports_image = registry_entry.supports_image if registry_entry else False
        supports_video = registry_entry.supports_video if registry_entry else False
        max_images = registry_entry.max_images_per_request if registry_entry else None
        known_caps = registry_entry.known_capabilities if registry_entry else False
        source: Literal["models_api", "registry", "runtime_fallback", "unknown"] = (
            registry_entry.source if registry_entry else "unknown"
        )
        details: dict[str, Any] = dict(registry_entry.details) if registry_entry else {}

        if api_meta is not None:
            details["models_api_meta"] = api_meta
            modalities = self._extract_modalities_from_api_meta(api_meta)
            if modalities is not None:
                supports_text = "text" in modalities or supports_text
                supports_image = "image" in modalities or "vision" in modalities
                supports_video = "video" in modalities
                known_caps = True
                source = "models_api"
            caps_obj = api_meta.get("capabilities")
            if isinstance(caps_obj, Mapping):
                if isinstance(caps_obj.get("vision"), bool):
                    supports_image = caps_obj["vision"]
                    known_caps = True
                    source = "models_api"
                if isinstance(caps_obj.get("video"), bool):
                    supports_video = caps_obj["video"]
                    known_caps = True
                    source = "models_api"
                if isinstance(caps_obj.get("tools"), bool):
                    supports_tools = caps_obj["tools"]
                    known_caps = True
                    source = "models_api"
            for flag_key, attr_name in (
                ("supports_image", "image"),
                ("supports_vision", "image"),
                ("supports_video", "video"),
                ("supports_tools", "tools"),
            ):
                if isinstance(api_meta.get(flag_key), bool):
                    if attr_name == "image":
                        supports_image = api_meta[flag_key]
                    elif attr_name == "video":
                        supports_video = api_meta[flag_key]
                    elif attr_name == "tools":
                        supports_tools = api_meta[flag_key]
                    known_caps = True
                    source = "models_api"

        if "image" in runtime_rejected:
            supports_image = False
            known_caps = True
            source = "runtime_fallback"
        if "video" in runtime_rejected:
            supports_video = False
            known_caps = True
            source = "runtime_fallback"
        if "tools" in runtime_rejected:
            supports_tools = False
            known_caps = True
            source = "runtime_fallback"
        if "json_mode" in runtime_rejected:
            supports_json_mode = False
            known_caps = True
            source = "runtime_fallback"

        if runtime_rejected:
            details["runtime_unsupported"] = sorted(runtime_rejected)

        return ModelCapabilities(
            model_id=model_id,
            available=available,
            supports_text=supports_text,
            supports_tools=supports_tools,
            supports_json_mode=supports_json_mode,
            supports_image=supports_image,
            supports_video=supports_video,
            known_capabilities=known_caps,
            max_images_per_request=max_images,
            source=source,
            details=details,
        )

    @staticmethod
    def _normalize_response_format(
        response_format: str | Mapping[str, Any] | None,
        response_schema: type[BaseModel] | None,
    ) -> dict[str, Any] | None:
        if response_format is None:
            return {"type": "json_object"} if response_schema is not None else None
        if isinstance(response_format, str):
            cleaned = response_format.strip().lower()
            if cleaned in {"json", "json_object"}:
                return {"type": "json_object"}
            return {"type": cleaned}
        return dict(response_format)

    @staticmethod
    def _should_parse_structured_json(
        expect_json: bool,
        response_schema: type[BaseModel] | None,
        normalized_fmt: Mapping[str, Any] | None,
    ) -> bool:
        if expect_json or response_schema is not None:
            return True
        if normalized_fmt is not None:
            return str(normalized_fmt.get("type", "")).strip().lower() in {
                "json_object",
                "json_schema",
            }
        return False

    def _execute_completion(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        temperature: float,
        max_tokens: int | None,
        timeout_seconds: float | None,
        response_format: dict[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        request_id: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "timeout": float(
                timeout_seconds if timeout_seconds is not None else self.settings.llm_timeout_seconds
            ),
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            with self._capability_lock:
                json_mode_unsupported = "json_mode" in self._runtime_unsupported.get(model, set())
            if not json_mode_unsupported:
                kwargs["response_format"] = response_format
        if tools:
            kwargs["tools"] = list(tools)
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            if parallel_tool_calls is not None and not _is_gemini_model(model):
                kwargs["parallel_tool_calls"] = parallel_tool_calls
        if extra_body is not None:
            kwargs["extra_body"] = dict(extra_body)

        retry_counter = {"count": 0}
        active_client = self._client_for_model(model)

        def _on_retry(_state: Any) -> None:
            retry_counter["count"] += 1

        start = time.perf_counter()
        try:
            try:
                raw_resp = run_with_nim_retry(
                    active_client.chat.completions.create,
                    config=self._retry_config,
                    sleep_fn=self._sleep_fn,
                    secrets=self._secrets(),
                    on_retry=_on_retry,
                    **kwargs,
                )
            except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
                if "response_format" in kwargs and _is_response_format_rejection(exc):
                    self._mark_runtime_unsupported(model, "json_mode")
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs.pop("response_format", None)
                    raw_resp = run_with_nim_retry(
                        active_client.chat.completions.create,
                        config=self._retry_config,
                        sleep_fn=self._sleep_fn,
                        secrets=self._secrets(),
                        on_retry=_on_retry,
                        **fallback_kwargs,
                    )
                elif "parallel_tool_calls" in kwargs and _is_parameter_rejection(
                    exc, "parallel_tool_calls"
                ):
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs.pop("parallel_tool_calls", None)
                    raw_resp = run_with_nim_retry(
                        active_client.chat.completions.create,
                        config=self._retry_config,
                        sleep_fn=self._sleep_fn,
                        secrets=self._secrets(),
                        on_retry=_on_retry,
                        **fallback_kwargs,
                    )
                else:
                    raise
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.ledger.record_error(
                model=model,
                error_type=type(exc).__name__,
                latency_ms=elapsed_ms,
                request_id=request_id,
                retries=retry_counter["count"],
                transient=False,
            )
            raise

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        choices = getattr(raw_resp, "choices", None) or []
        first_choice = choices[0] if choices else None
        message = getattr(first_choice, "message", None) if first_choice is not None else None

        content = _extract_content_text(message) if message is not None else ""
        tool_calls, warnings = _parse_tool_calls(message) if message is not None else ([], [])

        raw_model = _safe_str(getattr(raw_resp, "model", None)).strip()
        canonical_model = model
        finish_reason = _safe_str(getattr(first_choice, "finish_reason", None)) or None
        raw_id = _safe_str(getattr(raw_resp, "id", None)) or None

        usage = getattr(raw_resp, "usage", None)
        prompt_tokens = _safe_int(
            usage.get("prompt_tokens") if isinstance(usage, Mapping) else getattr(usage, "prompt_tokens", None),
            0,
        )
        completion_tokens = _safe_int(
            usage.get("completion_tokens") if isinstance(usage, Mapping) else getattr(usage, "completion_tokens", None),
            0,
        )
        cached_input_tokens = _extract_usage_detail_int(usage, "prompt_tokens_details", "cached_tokens")
        reasoning_tokens = _extract_usage_detail_int(usage, "completion_tokens_details", "reasoning_tokens")
        total_tokens = _safe_int(
            usage.get("total_tokens") if isinstance(usage, Mapping) else getattr(usage, "total_tokens", None),
            prompt_tokens + completion_tokens,
        )

        cost_usd = self.ledger.record_call(
            model=canonical_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_input_tokens=cached_input_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_ms=elapsed_ms,
            request_id=request_id,
            retries=retry_counter["count"],
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=canonical_model,
            provider_model=raw_model or None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_input_tokens=cached_input_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
            finish_reason=finish_reason,
            latency_ms=round(elapsed_ms, 3),
            raw_response_id=raw_id,
            retries=retry_counter["count"],
            warnings=warnings,
        )

    def _resolve_structured_output(
        self,
        initial_response: LLMResponse,
        *,
        base_messages: Sequence[Mapping[str, Any]],
        response_schema: type[BaseModel] | None,
        response_format: dict[str, Any] | None,
        temperature: float,
        max_tokens: int | None,
        timeout_seconds: float | None,
        max_validation_retries: int,
        request_id: str | None,
        extra_body: Mapping[str, Any] | None,
    ) -> LLMResponse:
        current = initial_response
        total_prompt = initial_response.prompt_tokens
        total_completion = initial_response.completion_tokens
        total_cached = initial_response.cached_input_tokens
        total_reasoning = initial_response.reasoning_tokens
        total_tok = initial_response.total_tokens
        total_cost = initial_response.estimated_cost_usd
        total_latency = initial_response.latency_ms
        total_retries = initial_response.retries
        warnings = list(initial_response.warnings)
        messages_history = [dict(m) for m in base_messages]

        attempts_remaining = max(0, int(max_validation_retries))
        while True:
            try:
                parsed_json = extract_json_from_text(current.content)
                parsed_model = (
                    response_schema.model_validate(parsed_json)
                    if response_schema is not None
                    else None
                )
                return LLMResponse(
                    content=current.content,
                    parsed_json=parsed_json,
                    parsed_model=parsed_model,
                    tool_calls=current.tool_calls,
                    model=current.model,
                    provider_model=current.provider_model,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_completion,
                    cached_input_tokens=total_cached,
                    reasoning_tokens=total_reasoning,
                    total_tokens=total_tok,
                    estimated_cost_usd=total_cost,
                    finish_reason=current.finish_reason,
                    latency_ms=round(total_latency, 3),
                    raw_response_id=current.raw_response_id,
                    fallback_used=initial_response.fallback_used,
                    fallback_reason=initial_response.fallback_reason,
                    retries=total_retries,
                    warnings=warnings,
                )
            except (StructuredOutputError, ValidationError) as exc:
                self.ledger.record_validation_error(
                    model=current.model,
                    error_type=type(exc).__name__,
                    request_id=request_id,
                )
                if attempts_remaining <= 0:
                    raise StructuredOutputError(
                        f"Structured output validation failed after retries: {exc}"
                    ) from exc
                attempts_remaining -= 1
                warnings.append(f"Validation recovery triggered: {type(exc).__name__}")
                schema_hint = ""
                if response_schema is not None:
                    schema_hint = (
                        f" Target JSON schema: {json.dumps(response_schema.model_json_schema())}"
                    )
                messages_history.append({"role": "assistant", "content": current.content})
                messages_history.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output failed JSON parsing/validation with error: "
                            f"{exc}.{schema_hint}\nReturn ONLY valid JSON fixing all errors."
                        ),
                    }
                )
                current = self._execute_completion(
                    model=current.model,
                    messages=messages_history,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    response_format=response_format,
                    request_id=request_id,
                    extra_body=extra_body,
                )
                total_prompt += current.prompt_tokens
                total_completion += current.completion_tokens
                total_cached += current.cached_input_tokens
                total_reasoning += current.reasoning_tokens
                total_tok += current.total_tokens
                total_cost = (total_cost + current.estimated_cost_usd).quantize(
                    _COST_QUANT, rounding=ROUND_HALF_UP
                )
                total_latency += current.latency_ms
                total_retries += current.retries
                warnings.extend(current.warnings)

    def _ordered_candidates(
        self,
        primary: str,
        fallbacks: Sequence[str],
    ) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for candidate in (primary, *fallbacks):
            cleaned = candidate.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
        return ordered

    def chat_complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        fallback_models: Sequence[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        response_format: str | Mapping[str, Any] | None = None,
        response_schema: type[BaseModel] | None = None,
        expect_json: bool = False,
        max_validation_retries: int = 1,
        request_id: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Run a text chat completion with optional JSON extraction and Pydantic recovery."""
        primary_model = model or self.settings.nvidia_main_model
        candidates = self._ordered_candidates(
            primary_model,
            fallback_models if fallback_models is not None else self._fallback_chat_models,
        )
        normalized_fmt = self._normalize_response_format(response_format, response_schema)

        last_exc: Exception | None = None
        response: LLMResponse | None = None
        for idx, candidate in enumerate(candidates):
            with self._capability_lock:
                if "daily_quota" in self._runtime_unsupported.get(candidate, set()) and idx + 1 < len(candidates):
                    continue
            try:
                response = self._execute_completion(
                    model=candidate,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    response_format=normalized_fmt,
                    request_id=request_id,
                    extra_body=extra_body,
                )
                if idx > 0:
                    response.fallback_used = True
                    response.fallback_reason = f"fallback_from_{primary_model}"
                break
            except (openai.NotFoundError, openai.RateLimitError) as exc:
                if isinstance(exc, openai.RateLimitError) and (
                    "perday" in str(exc).lower() or "generaterequestsperday" in str(exc).lower()
                ):
                    self._mark_runtime_unsupported(candidate, "daily_quota")
                last_exc = exc
                logger.warning(
                    "Model %s unavailable or rate-limited; trying fallback if configured: %s",
                    candidate,
                    redact_secrets(str(exc), secrets=self._secrets()),
                )
                continue

        if response is None:
            if isinstance(last_exc, openai.RateLimitError):
                raise last_exc
            raise CapabilityError(
                f"No configured chat model succeeded for request (last error: {last_exc})."
            ) from last_exc

        if self._should_parse_structured_json(expect_json, response_schema, normalized_fmt):
            return self._resolve_structured_output(
                response,
                base_messages=messages,
                response_schema=response_schema,
                response_format=normalized_fmt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                max_validation_retries=max_validation_retries,
                request_id=request_id,
                extra_body=extra_body,
            )
        return response

    def chat_with_tools(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any] | Any],
        *,
        model: str | None = None,
        tool_choice: str | Mapping[str, Any] | None = "auto",
        parallel_tool_calls: bool | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        request_id: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Run a function/tool-calling chat completion and return parsed tool call records."""
        target_model = model or self.settings.nvidia_main_model
        converted_tools = [_convert_tool_definition(tool) for tool in tools]
        candidates = self._ordered_candidates(target_model, self._fallback_chat_models)
        last_exc: Exception | None = None
        for idx, candidate in enumerate(candidates):
            with self._capability_lock:
                if "daily_quota" in self._runtime_unsupported.get(candidate, set()) and idx + 1 < len(candidates):
                    continue
            try:
                resp = self._execute_completion(
                    model=candidate,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    tools=converted_tools,
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                    request_id=request_id,
                    extra_body=extra_body,
                )
                if idx > 0:
                    resp.fallback_used = True
                    resp.fallback_reason = f"fallback_from_{target_model}"
                return resp
            except (openai.NotFoundError, openai.RateLimitError) as exc:
                if isinstance(exc, openai.RateLimitError) and (
                    "perday" in str(exc).lower() or "generaterequestsperday" in str(exc).lower()
                ):
                    self._mark_runtime_unsupported(candidate, "daily_quota")
                last_exc = exc
                if idx + 1 >= len(candidates):
                    raise
                logger.warning(
                    "Tool model %s unavailable or rate-limited; trying fallback: %s",
                    candidate,
                    redact_secrets(str(exc), secrets=self._secrets()),
                )
                continue
        if last_exc is not None:  # pragma: no cover
            raise last_exc
        raise CapabilityError(f"No chat model succeeded for {target_model}")

    def _run_multimodal_over_candidates(
        self,
        *,
        candidates: Sequence[str],
        modality: Literal["image", "video"],
        messages: Sequence[Mapping[str, Any]],
        primary_model: str,
        temperature: float,
        max_tokens: int | None,
        timeout_seconds: float | None,
        response_format: dict[str, Any] | None,
        request_id: str | None,
        extra_body: Mapping[str, Any] | None,
        fallback_reason_override: str | None = None,
    ) -> tuple[LLMResponse | None, list[str]]:
        rejection_reasons: list[str] = []
        for idx, candidate in enumerate(candidates):
            with self._capability_lock:
                if "daily_quota" in self._runtime_unsupported.get(candidate, set()) and idx + 1 < len(candidates):
                    rejection_reasons.append(f"{candidate}: daily quota exhausted")
                    continue
            caps = self.check_model_capabilities(candidate)
            if not caps.available:
                rejection_reasons.append(f"{candidate}: unavailable in /models")
                continue
            if modality == "video" and not caps.supports_video:
                rejection_reasons.append(f"{candidate}: video modality not supported ({caps.source})")
                continue
            if modality == "image" and caps.known_capabilities and not caps.supports_image:
                rejection_reasons.append(f"{candidate}: image modality not supported ({caps.source})")
                continue

            try:
                resp = self._execute_completion(
                    model=candidate,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    response_format=response_format,
                    request_id=request_id,
                    extra_body=extra_body,
                )
                if fallback_reason_override is not None:
                    resp.fallback_used = True
                    resp.fallback_reason = fallback_reason_override
                elif candidate != primary_model:
                    resp.fallback_used = True
                    resp.fallback_reason = f"{modality}_fallback_from_{primary_model}"
                return resp, rejection_reasons
            except (
                openai.BadRequestError,
                openai.NotFoundError,
                openai.RateLimitError,
                openai.UnprocessableEntityError,
            ) as exc:
                if isinstance(exc, openai.RateLimitError) or _is_modality_or_model_rejection(exc):
                    if isinstance(exc, openai.RateLimitError) and (
                        "perday" in str(exc).lower() or "generaterequestsperday" in str(exc).lower()
                    ):
                        self._mark_runtime_unsupported(candidate, "daily_quota")
                    elif not isinstance(exc, openai.RateLimitError):
                        self._mark_runtime_unsupported(candidate, modality)
                    msg = redact_secrets(str(exc), secrets=self._secrets())
                    logger.warning(
                        "Model %s rejected %s payload; routing via fallback if available: %s",
                        candidate,
                        modality,
                        msg,
                    )
                    rejection_reasons.append(f"{candidate}: {type(exc).__name__}")
                    continue
                raise
        return None, rejection_reasons

    def vision_complete(
        self,
        prompt: str,
        *,
        images: Sequence[str | Path | bytes | Mapping[str, Any]] = (),
        video_url: str | Path | None = None,
        storyboard_frames: Sequence[str | Path | bytes | Mapping[str, Any]] = (),
        system_prompt: str | None = None,
        model: str | None = None,
        fallback_models: Sequence[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        response_format: str | Mapping[str, Any] | None = None,
        response_schema: type[BaseModel] | None = None,
        expect_json: bool = False,
        max_validation_retries: int = 1,
        request_id: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Analyze images or video (with automatic fallback & frame-storyboard routing)."""
        if not images and video_url is None and not storyboard_frames:
            raise ValueError("vision_complete requires at least one image, video_url, or storyboard frame.")

        primary_model = model or self.settings.nvidia_vision_model
        candidates = self._ordered_candidates(
            primary_model,
            fallback_models if fallback_models is not None else self._fallback_vision_models,
        )
        normalized_fmt = self._normalize_response_format(response_format, response_schema)

        def _build_messages(media_parts: list[dict[str, Any]], prompt_text: str) -> list[dict[str, Any]]:
            msgs: list[dict[str, Any]] = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt_text}, *media_parts],
                }
            )
            return msgs

        rejection_reasons: list[str] = []
        used_messages: list[dict[str, Any]] = []
        response: LLMResponse | None = None

        if video_url is not None:
            video_parts = [_encode_video_part(video_url)]
            used_messages = _build_messages(video_parts, prompt)
            response, video_rejections = self._run_multimodal_over_candidates(
                candidates=candidates,
                modality="video",
                messages=used_messages,
                primary_model=primary_model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                response_format=normalized_fmt,
                request_id=request_id,
                extra_body=extra_body,
            )
            rejection_reasons.extend(video_rejections)

            if response is None:
                frame_inputs = list(storyboard_frames) + list(images)
                if frame_inputs:
                    frame_parts = [_encode_image_part(item) for item in frame_inputs]
                    storyboard_prompt = (
                        f"{prompt}\n\n[Evaluated via ordered storyboard keyframes because native video input was unavailable.]"
                    )
                    used_messages = _build_messages(frame_parts, storyboard_prompt)
                    response, frame_rejections = self._run_multimodal_over_candidates(
                        candidates=candidates,
                        modality="image",
                        messages=used_messages,
                        primary_model=primary_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_seconds=timeout_seconds,
                        response_format=normalized_fmt,
                        request_id=request_id,
                        extra_body=extra_body,
                        fallback_reason_override="video_unsupported_storyboard_fallback",
                    )
                    rejection_reasons.extend(frame_rejections)
        else:
            all_images = list(images) + list(storyboard_frames)
            image_parts = [_encode_image_part(item) for item in all_images]
            used_messages = _build_messages(image_parts, prompt)
            response, img_rejections = self._run_multimodal_over_candidates(
                candidates=candidates,
                modality="image",
                messages=used_messages,
                primary_model=primary_model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                response_format=normalized_fmt,
                request_id=request_id,
                extra_body=extra_body,
            )
            rejection_reasons.extend(img_rejections)

        if response is None:
            raise CapabilityError(
                "No configured multimodal model could process the request: "
                + "; ".join(rejection_reasons)
            )

        if self._should_parse_structured_json(expect_json, response_schema, normalized_fmt):
            return self._resolve_structured_output(
                response,
                base_messages=used_messages,
                response_schema=response_schema,
                response_format=normalized_fmt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                max_validation_retries=max_validation_retries,
                request_id=request_id,
                extra_body=extra_body,
            )
        return response

    def get_usage_summary(self, *, request_count: int | None = None) -> UsageSummary:
        """Return aggregated token, latency, error, and cost summary from the ledger."""
        return self.ledger.get_summary(request_count=request_count)


def build_default_llm_client(
    settings: Settings,
    *,
    ledger: TokenUsageLedger | None = None,
) -> NVIDIANIMClient | None:
    """Build the default multi-provider client with fallbacks and retry config."""
    has_nim = bool(settings.nvidia_api_key.strip())
    has_gem = bool(settings.gemini_api_key.strip())
    if not (has_nim or has_gem):
        return None

    chat_fallbacks = (
        [
            m
            for m in (
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                *(
                    ["minimaxai/minimax-m3.1-flash", "nvidia/nemotron-3.5-lightning-30b-a3b"]
                    if has_nim
                    else []
                ),
            )
            if m != settings.nvidia_main_model
        ]
        if _is_gemini_model(settings.nvidia_main_model)
        else []
    )
    vision_fallbacks = (
        [
            m
            for m in (
                "gemini-3.1-flash-lite",
                *(
                    ["nvidia/nemotron-3.5-super-vl-120b-a12b"]
                    if has_nim
                    else []
                ),
            )
            if m != settings.nvidia_vision_model
        ]
        if _is_gemini_model(settings.nvidia_vision_model)
        else []
    )
    return NVIDIANIMClient(
        settings=settings,
        ledger=ledger or TokenUsageLedger(),
        fallback_chat_models=chat_fallbacks,
        fallback_vision_models=vision_fallbacks,
        retry_config=RetryConfig(
            max_retries=max(settings.llm_max_retries, 4),
            max_wait_seconds=35.0,
        ),
    )
