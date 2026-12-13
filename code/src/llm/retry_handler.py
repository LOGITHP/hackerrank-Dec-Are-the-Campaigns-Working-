"""Tenacity retry handlers and secret-safe error formatting for NVIDIA NIM calls."""

from __future__ import annotations

import functools
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, ParamSpec, Sequence, TypeVar

import httpx
import openai
import requests
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_base, wait_exponential_jitter

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

_SECRET_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"nvapi-[A-Za-z0-9_-]+"), "***REDACTED***"),
    (re.compile(r"AIza[A-Za-z0-9_-]{16,}"), "***REDACTED***"),
    (re.compile(r"sk-[A-Za-z0-9_-]{8,}"), "***REDACTED***"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1***REDACTED***"),
    (re.compile(r"(?i)(api[_-]?key\s*[:=]\s*['\"]?)[^\s,'\"]+"), r"\1***REDACTED***"),
)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    pattern for pattern, _ in _SECRET_REPLACEMENTS
)


def redact_secrets(text: str, *, secrets: Sequence[str] = ()) -> str:
    """Mask API keys and bearer tokens so credentials never appear in logs or errors."""
    if not text:
        return text

    redacted = text
    for secret in secrets:
        cleaned = secret.strip() if isinstance(secret, str) else ""
        if len(cleaned) >= 4:
            redacted = redacted.replace(cleaned, "***REDACTED***")

    for pattern, repl in _SECRET_REPLACEMENTS:
        redacted = pattern.sub(repl, redacted)
    return redacted


def is_transient_nim_error(exc: BaseException) -> bool:
    """Return True only for transient rate-limit, timeout, 5xx, or connection errors."""
    msg_lower = str(exc).lower()
    if "perday" in msg_lower or "generaterequestsperday" in msg_lower:
        return False

    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.InternalServerError,
            openai.APIConnectionError,
        ),
    ):
        return True

    if isinstance(exc, openai.APIStatusError):
        return getattr(exc, "status_code", None) in TRANSIENT_STATUS_CODES

    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            requests.Timeout,
            requests.ConnectionError,
        ),
    ):
        return True

    if isinstance(exc, (httpx.HTTPStatusError, requests.HTTPError)):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return status_code in TRANSIENT_STATUS_CODES

    return False


def extract_retry_after_seconds(exc: BaseException | None) -> float | None:
    """Parse numeric Retry-After header or Gemini RetryInfo delay from error responses."""
    if exc is None:
        return None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    raw_val: Any = None
    if headers and hasattr(headers, "get"):
        raw_val = headers.get("retry-after") or headers.get("Retry-After")

    if raw_val is not None:
        try:
            parsed = float(str(raw_val).strip())
            return max(0.0, parsed)
        except (TypeError, ValueError):
            pass

    text = str(exc)
    if "perday" in text.lower() or "generaterequestsperday" in text.lower():
        return None
    for pat in (
        r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"retryDelay['\"]?\s*:\s*['\"]([0-9]+(?:\.[0-9]+)?)s",
    ):
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            try:
                sec = float(match.group(1))
                if 0.0 <= sec <= 35.0:
                    return sec + 0.5
            except ValueError:
                pass
    return None


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for Tenacity exponential backoff retries."""

    max_retries: int = 3
    min_wait_seconds: float = 0.5
    max_wait_seconds: float = 16.0
    exp_base: float = 2.0
    jitter_seconds: float = 0.25

    def normalized(self) -> RetryConfig:
        """Return clamped non-negative retry configuration."""
        max_retries = max(0, int(self.max_retries))
        min_wait = max(0.0, float(self.min_wait_seconds))
        max_wait = max(min_wait, float(self.max_wait_seconds))
        exp_base = max(1.0, float(self.exp_base))
        jitter = max(0.0, float(self.jitter_seconds))
        return RetryConfig(
            max_retries=max_retries,
            min_wait_seconds=min_wait,
            max_wait_seconds=max_wait,
            exp_base=exp_base,
            jitter_seconds=jitter,
        )


class _RetryAfterAwareWait(wait_base):
    """Combine exponential jitter backoff with optional Retry-After response header."""

    def __init__(self, config: RetryConfig) -> None:
        self._config = config.normalized()
        self._base_wait = wait_exponential_jitter(
            initial=self._config.min_wait_seconds,
            max=self._config.max_wait_seconds,
            exp_base=self._config.exp_base,
            jitter=self._config.jitter_seconds,
        )

    def __call__(self, retry_state: RetryCallState) -> float:
        base_delay = float(self._base_wait(retry_state))
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        retry_after = extract_retry_after_seconds(exc)
        if retry_after is not None:
            bounded_retry_after = min(retry_after, self._config.max_wait_seconds)
            return max(base_delay, bounded_retry_after)
        return min(base_delay, self._config.max_wait_seconds)


def build_nim_retryer(
    config: RetryConfig | None = None,
    *,
    sleep_fn: Callable[[float], None] | None = None,
    secrets: Sequence[str] = (),
    on_retry: Callable[[RetryCallState], None] | None = None,
) -> Retrying:
    """Create a configured Tenacity Retrying controller for NVIDIA NIM calls."""
    cfg = (config or RetryConfig()).normalized()

    def _before_sleep(retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        err_name = type(exc).__name__ if exc is not None else "UnknownError"
        err_msg = redact_secrets(str(exc), secrets=secrets) if exc is not None else ""
        next_action = retry_state.next_action
        sleep_s = getattr(next_action, "sleep", 0.0) if next_action is not None else 0.0
        logger.warning(
            "Transient NVIDIA NIM error (%s) on attempt %d/%d; retrying in %.2fs: %s",
            err_name,
            retry_state.attempt_number,
            cfg.max_retries + 1,
            sleep_s,
            err_msg,
        )
        if on_retry is not None:
            on_retry(retry_state)

    return Retrying(
        stop=stop_after_attempt(cfg.max_retries + 1),
        wait=_RetryAfterAwareWait(cfg),
        retry=retry_if_exception(is_transient_nim_error),
        sleep=sleep_fn or time.sleep,
        before_sleep=_before_sleep,
        reraise=True,
    )


def run_with_nim_retry(
    func: Callable[..., T],
    *args: Any,
    config: RetryConfig | None = None,
    max_retries: int | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    secrets: Sequence[str] = (),
    on_retry: Callable[[RetryCallState], None] | None = None,
    **kwargs: Any,
) -> T:
    """Execute a callable under the NVIDIA NIM Tenacity retry policy."""
    cfg = config or RetryConfig()
    if max_retries is not None:
        cfg = RetryConfig(
            max_retries=max_retries,
            min_wait_seconds=cfg.min_wait_seconds,
            max_wait_seconds=cfg.max_wait_seconds,
            exp_base=cfg.exp_base,
            jitter_seconds=cfg.jitter_seconds,
        )
    retryer = build_nim_retryer(
        cfg,
        sleep_fn=sleep_fn,
        secrets=secrets,
        on_retry=on_retry,
    )
    return retryer(func, *args, **kwargs)


def with_nim_retry(
    func: Callable[P, T] | None = None,
    *,
    max_retries: int = 3,
    min_wait_seconds: float = 0.5,
    max_wait_seconds: float = 16.0,
    exp_base: float = 2.0,
    jitter_seconds: float = 0.25,
    sleep_fn: Callable[[float], None] | None = None,
    secrets: Sequence[str] = (),
) -> Any:
    """Decorator applying Tenacity exponential backoff retries for NVIDIA NIM calls.

    Supports both ``@with_nim_retry`` and ``@with_nim_retry(max_retries=3, ...)``.
    """
    cfg = RetryConfig(
        max_retries=max_retries,
        min_wait_seconds=min_wait_seconds,
        max_wait_seconds=max_wait_seconds,
        exp_base=exp_base,
        jitter_seconds=jitter_seconds,
    )

    def decorator(target: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(target)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return run_with_nim_retry(
                target,
                *args,
                config=cfg,
                sleep_fn=sleep_fn,
                secrets=secrets,
                **kwargs,
            )

        return wrapper

    if func is not None and callable(func):
        return decorator(func)
    return decorator
