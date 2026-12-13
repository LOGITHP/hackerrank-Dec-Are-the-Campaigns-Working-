"""Typed ToolRegistry, @registered_tool decorator, JSONL logging, and LangChain export."""

from __future__ import annotations

import contextvars
import json
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from data_foundation.audit import utc_now_iso
from data_foundation.evidence_builder import build_case_evidence_package_direct
from data_foundation.ingestion import sync_dataset
from data_foundation.models import CaseEvidencePackage
from src.config import Settings, get_settings
from src.data.pandas_loader import PandasAnalyticsLoader
from src.data.sqlalchemy_models import SQLAlchemyRepository
from src.llm.llm_client import CapabilityError, MissingAPIKeyError
from src.llm.retry_handler import redact_secrets
from src.media.asset_loader import MediaNotFoundError, MediaPathError

SPEC_TOOL_NAMES_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "request": (
        "validate_request",
        "parse_request",
        "load_campaign_brief",
        "extract_question_rules",
        "extract_campaign_objective",
        "extract_metric_requirements",
        "extract_financial_formula",
        "extract_timing_rules",
    ),
    "scope": (
        "load_case_scopes",
        "normalize_scope_dimensions",
        "detect_scope_collisions",
        "resolve_scope_eligibility",
        "resolve_scope_caps",
        "validate_scope_assignment",
    ),
    "delivery": (
        "load_delivery_records",
        "validate_delivery_records",
        "resolve_delivery_duplicates",
        "resolve_delivery_scope_relationships",
    ),
    "report": (
        "load_outcome_reports",
        "load_secondary_reports",
        "resolve_report_versions",
        "resolve_provisional_reports",
        "resolve_settled_reports",
        "filter_reports_as_of",
        "validate_report_effective_dates",
        "reconcile_outcome_reports",
        "validate_metric_quality",
        "aggregate_valid_metrics",
    ),
    "advertisement": (
        "load_ad_catalog",
        "normalize_ad_fields",
        "resolve_ad_media_paths",
        "load_ad_limits",
        "resolve_effective_ad_limits",
        "validate_ad_scope_compatibility",
    ),
    "experiment": (
        "load_ab_tests",
        "resolve_ab_test_arms",
        "validate_randomization",
        "validate_test_comparability",
        "analyze_ab_test",
        "calculate_test_lift",
        "calculate_test_confidence",
        "evaluate_test_settlement_rules",
    ),
    "media": (
        "discover_media_assets",
        "load_media_metadata",
        "inspect_image_asset",
        "inspect_video_asset",
        "extract_video_frames",
        "extract_video_audio",
        "extract_video_transcript",
        "run_ocr",
        "analyze_visual_creative",
        "analyze_video_storyboard",
        "analyze_cta_placement",
        "analyze_brand_visibility",
        "analyze_product_visibility",
        "analyze_message_clarity",
        "analyze_creative_consistency",
        "load_video_segment_metrics",
        "correlate_creative_features_with_performance",
        "build_creative_evidence",
    ),
    "analytics": (
        "build_evidence_package",
        "calculate_metric_statistics",
        "calculate_conversion_rates",
        "calculate_ad_performance",
        "calculate_scope_performance",
        "calculate_creative_performance",
        "calculate_ab_test_performance",
        "calculate_net_value",
        "calculate_ad_contribution",
        "calculate_campaign_costs",
        "calculate_reservation_price",
        "calculate_allocation_value",
    ),
    "decision": (
        "generate_candidate_allocation",
        "optimize_allocation",
        "enforce_scope_capacity",
        "enforce_ad_limits",
        "validate_campaign_constraints",
        "validate_financial_constraints",
        "validate_allocation",
        "repair_allocation",
        "format_final_response",
        "validate_output_schema",
    ),
}

_LOG_LOCK = threading.Lock()


class ToolError(BaseModel):
    """Structured error schema returned when input validation or tool execution fails."""

    model_config = ConfigDict(extra="forbid")

    ok: Literal[False] = False
    tool_name: str
    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)


class ToolOutputBase(BaseModel):
    """Shared base output schema ensuring provenance and status fields on every tool."""

    ok: Literal[True] = True
    tool_name: str = ""
    source_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ToolExecutionLogEntry(BaseModel):
    """Structured JSONL execution audit entry."""

    timestamp: str
    tool_name: str
    category: str
    status: Literal["success", "error"]
    duration_ms: float
    source_ids: list[str] = Field(default_factory=list)
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None


class CaseToolInput(BaseModel):
    """Common input schema for tools operating on a single case_id."""

    case_id: str = Field(min_length=1, description="Canonical case_id (e.g., 'case_01').")
    dataset_dir: str | None = None
    cache_dir: str | None = None


class OptionalCaseToolInput(BaseModel):
    """Common input schema for tools accepting an optional case_id."""

    case_id: str | None = None
    dataset_dir: str | None = None
    cache_dir: str | None = None


def dedupe_source_ids(*items: str | Iterable[str] | None) -> list[str]:
    """Deduplicate canonical provenance source_ids while preserving deterministic order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
        else:
            for sub in item:
                if isinstance(sub, str):
                    cleaned = sub.strip()
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        ordered.append(cleaned)
    return ordered


def dump_models(items: Sequence[BaseModel]) -> list[dict[str, Any]]:
    """Serialize a sequence of Pydantic models into JSON-compatible dictionaries."""
    return [item.model_dump(mode="json") for item in items]


def resolve_settings(
    *,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Settings:
    """Resolve runtime Settings with optional isolated dataset_dir / cache_dir overrides."""
    base = get_settings()
    updates: dict[str, Any] = {}
    if dataset_dir is not None and str(dataset_dir).strip():
        ds = Path(dataset_dir).resolve()
        updates.update(
            {
                "dataset_dir": ds,
                "media_dir": ds / "media",
                "briefs_dir": ds / "campaign_briefs",
            }
        )
    if cache_dir is not None and str(cache_dir).strip():
        cd = Path(cache_dir).resolve()
        updates.update(
            {
                "cache_dir": cd,
                "normalized_db_path": cd / "normalized.sqlite",
                "manifest_path": cd / "manifest.json",
                "audit_log_path": cd / "audit_log.jsonl",
                "creative_cache_dir": cd / "creative_cache",
                "traces_dir": cd / "traces",
            }
        )
    return base.model_copy(update=updates) if updates else base


def open_repository(
    *,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    auto_sync: bool = True,
) -> SQLAlchemyRepository:
    """Open a typed SQLAlchemyRepository using resolved runtime settings."""
    cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    return SQLAlchemyRepository(
        db_path=cfg.normalized_db_path,
        dataset_dir=cfg.dataset_dir,
        cache_dir=cfg.cache_dir,
        auto_sync=auto_sync,
    )


def open_pandas_loader(
    *,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    auto_sync: bool = True,
) -> PandasAnalyticsLoader:
    """Open a safe PandasAnalyticsLoader using resolved runtime settings."""
    cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    return PandasAnalyticsLoader(
        db_path=cfg.normalized_db_path,
        dataset_dir=cfg.dataset_dir,
        cache_dir=cfg.cache_dir,
        auto_sync=auto_sync,
    )


_CASE_PKG_CACHE: contextvars.ContextVar[
    dict[tuple[str, str, str], CaseEvidencePackage] | None
] = contextvars.ContextVar("tool_registry_case_pkg_cache", default=None)


@contextmanager
def use_case_package_cache() -> Iterator[dict[tuple[str, str, str], CaseEvidencePackage]]:
    """Scope an in-memory CaseEvidencePackage cache across one case or batch run."""
    existing = _CASE_PKG_CACHE.get()
    if existing is not None:
        yield existing
        return
    scoped: dict[tuple[str, str, str], CaseEvidencePackage] = {}
    token = _CASE_PKG_CACHE.set(scoped)
    try:
        yield scoped
    finally:
        _CASE_PKG_CACHE.reset(token)


def load_case_package(
    case_id: str,
    *,
    dataset_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    force_sync: bool = False,
) -> CaseEvidencePackage:
    """Load or build the deterministic CaseEvidencePackage for one case_id."""
    cfg = resolve_settings(dataset_dir=dataset_dir, cache_dir=cache_dir)
    cache = _CASE_PKG_CACHE.get()
    key = (case_id, str(cfg.dataset_dir), str(cfg.cache_dir))
    if cache is not None:
        if force_sync:
            cache.clear()
        elif key in cache:
            return cache[key]
    pkg = build_case_evidence_package_direct(
        case_id,
        dataset_dir=cfg.dataset_dir,
        cache_dir=cfg.cache_dir,
        force_sync=force_sync,
    )
    if cache is not None:
        cache[key] = pkg
    return pkg


def _active_secrets() -> tuple[str, ...]:
    cfg = get_settings()
    return tuple(
        s for s in (cfg.nvidia_api_key, cfg.gemini_api_key, *cfg.gemini_api_keys, cfg.openai_api_key) if s
    )


def _redact_value(value: Any, *, secrets: Sequence[str], max_str_len: int = 512) -> Any:
    if isinstance(value, str):
        redacted = redact_secrets(value, secrets=secrets)
        if len(redacted) > max_str_len:
            return redacted[:max_str_len] + "...[truncated]"
        return redacted
    if isinstance(value, Path):
        return redact_secrets(str(value), secrets=secrets)
    if isinstance(value, dict):
        return {
            str(k): _redact_value(v, secrets=secrets, max_str_len=max_str_len)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _redact_value(item, secrets=secrets, max_str_len=max_str_len)
            for item in value[:25]
        ]
    return value


def _classify_exception(exc: Exception) -> str:
    if isinstance(exc, (ValidationError, ValueError, TypeError)):
        return "validation_error"
    if isinstance(exc, MediaPathError):
        return "path_security_error"
    if isinstance(exc, (MediaNotFoundError, KeyError, FileNotFoundError)):
        return "not_found"
    if isinstance(exc, MissingAPIKeyError):
        return "missing_api_key"
    if isinstance(exc, CapabilityError):
        return "capability_error"
    return "execution_error"


def _append_execution_log(log_path: Path, entry: ToolExecutionLogEntry) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry.model_dump(mode="json"), ensure_ascii=False, default=str) + "\n"
    with _LOG_LOCK:
        with log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)


class RegisteredTool:
    """Typed, self-documenting, JSONL-logged tool wrapper with LangChain export."""

    def __init__(
        self,
        *,
        name: str,
        category: str,
        description: str,
        input_schema: type[BaseModel],
        output_schema: type[ToolOutputBase],
        error_schema: type[ToolError] = ToolError,
        func: Callable[[Any], Any],
        is_startup: bool = False,
        default_log_path: Path | None = None,
    ) -> None:
        self.name = name
        self.category = category
        self.description = description
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.error_schema = error_schema
        self.func = func
        self.is_startup = is_startup
        self.default_log_path = default_log_path
        self._lc_tool: BaseTool | None = None

    def _resolve_log_path(
        self,
        raw_payload: dict[str, Any],
        explicit_log_path: Path | None,
    ) -> Path:
        if explicit_log_path is not None:
            return explicit_log_path
        if self.default_log_path is not None:
            return self.default_log_path
        raw_cache = raw_payload.get("cache_dir")
        if isinstance(raw_cache, (str, Path)) and str(raw_cache).strip():
            return Path(raw_cache) / "tool_executions.jsonl"
        return get_settings().cache_dir / "tool_executions.jsonl"

    def execute(
        self,
        payload: dict[str, Any] | BaseModel | None = None,
        /,
        *,
        log_path: Path | None = None,
        **kwargs: Any,
    ) -> BaseModel:
        """Validate inputs, delegate to handler, enforce output/error schema, and log JSONL."""
        if payload is None:
            raw_payload = dict(kwargs)
        elif isinstance(payload, BaseModel):
            raw_payload = payload.model_dump()
            raw_payload.update(kwargs)
        elif isinstance(payload, dict):
            raw_payload = {**payload, **kwargs}
        else:
            raw_payload = {"value": payload, **kwargs}

        resolved_log = self._resolve_log_path(raw_payload, log_path)
        secrets = _active_secrets()
        safe_input = _redact_value(raw_payload, secrets=secrets)
        t0 = time.perf_counter()

        try:
            validated_input = self.input_schema.model_validate(raw_payload)
            raw_result = self.func(validated_input)
            if isinstance(raw_result, self.output_schema):
                result_model = raw_result
            elif isinstance(raw_result, BaseModel):
                result_model = self.output_schema.model_validate(raw_result.model_dump())
            elif isinstance(raw_result, dict):
                result_model = self.output_schema.model_validate(raw_result)
            else:
                raise TypeError(
                    f"Tool {self.name!r} returned {type(raw_result).__name__}, "
                    f"expected {self.output_schema.__name__} or dict"
                )

            source_ids = dedupe_source_ids(getattr(result_model, "source_ids", []))
            result_model = result_model.model_copy(
                update={"tool_name": self.name, "source_ids": source_ids}
            )
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            _append_execution_log(
                resolved_log,
                ToolExecutionLogEntry(
                    timestamp=utc_now_iso(),
                    tool_name=self.name,
                    category=self.category,
                    status="success",
                    duration_ms=duration_ms,
                    source_ids=source_ids,
                    input_summary=safe_input if isinstance(safe_input, dict) else {"raw": safe_input},
                    output_summary={
                        "ok": True,
                        "source_ids_count": len(source_ids),
                        "warnings_count": len(getattr(result_model, "warnings", [])),
                    },
                ),
            )
            return result_model

        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            error_code = _classify_exception(exc)
            safe_msg = redact_secrets(str(exc), secrets=secrets) or type(exc).__name__
            err_details: dict[str, Any] = {"exception_type": type(exc).__name__}
            if isinstance(exc, ValidationError):
                err_details["validation_errors"] = [
                    {
                        "loc": [str(part) for part in err.get("loc", ())],
                        "msg": redact_secrets(str(err.get("msg", "")), secrets=secrets),
                        "type": err.get("type", ""),
                    }
                    for err in exc.errors()
                ]
            candidate_ids: list[str] = []
            for id_key in ("case_id", "campaign_id", "scope_id", "ad_id", "comparison_id"):
                val = raw_payload.get(id_key)
                if isinstance(val, str) and val.strip():
                    candidate_ids.append(redact_secrets(val.strip(), secrets=secrets))
            source_ids = dedupe_source_ids(candidate_ids)

            err_model = self.error_schema(
                tool_name=self.name,
                error_code=error_code,
                message=safe_msg,
                details=err_details,
                source_ids=source_ids,
            )
            _append_execution_log(
                resolved_log,
                ToolExecutionLogEntry(
                    timestamp=utc_now_iso(),
                    tool_name=self.name,
                    category=self.category,
                    status="error",
                    duration_ms=duration_ms,
                    source_ids=source_ids,
                    input_summary=safe_input if isinstance(safe_input, dict) else {"raw": safe_input},
                    output_summary={"ok": False, "error_code": error_code},
                    error_code=error_code,
                    error_message=safe_msg,
                ),
            )
            return err_model

    def invoke(
        self,
        payload: dict[str, Any] | BaseModel | None = None,
        /,
        *,
        log_path: Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute tool and return a JSON-serializable dictionary."""
        return self.execute(payload, log_path=log_path, **kwargs).model_dump(mode="json")

    def as_langchain_tool(self) -> BaseTool:
        """Export this RegisteredTool as a LangChain StructuredTool for LangGraph binding."""
        if self._lc_tool is None:
            tool_ref = self

            def _runner(**kwargs: Any) -> dict[str, Any]:
                return tool_ref.invoke(kwargs, log_path=tool_ref.default_log_path)

            self._lc_tool = StructuredTool.from_function(
                func=_runner,
                name=self.name,
                description=self.description,
                args_schema=self.input_schema,
            )
        return self._lc_tool


class ToolRegistry:
    """Central registry holding all typed campaign tools and LangChain bindings."""

    def __init__(self, *, log_path: Path | None = None) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._order: list[str] = []
        self.log_path = log_path

    def register(self, tool: RegisteredTool) -> RegisteredTool:
        """Register a RegisteredTool instance; rejects duplicate names."""
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {tool.name!r}")
        if self.log_path is not None and tool.default_log_path is None:
            tool.default_log_path = self.log_path
        self._tools[tool.name] = tool
        self._order.append(tool.name)
        return tool

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> RegisteredTool:
        if name not in self._tools:
            raise KeyError(f"Unknown registered tool: {name!r}")
        return self._tools[name]

    def list_names(self, *, category: str | None = None) -> list[str]:
        return [t.name for t in self.list_tools(category=category)]

    def list_tools(self, *, category: str | None = None) -> list[RegisteredTool]:
        tools = [self._tools[n] for n in self._order]
        if category is not None:
            tools = [t for t in tools if t.category == category]
        return tools

    def get_startup_tools(self) -> list[RegisteredTool]:
        return [self._tools[n] for n in self._order if self._tools[n].is_startup]

    def execute(
        self,
        name: str,
        payload: dict[str, Any] | BaseModel | None = None,
        /,
        *,
        log_path: Path | None = None,
        **kwargs: Any,
    ) -> BaseModel:
        tool = self.get(name)
        return tool.execute(payload, log_path=log_path or self.log_path, **kwargs)

    def invoke(
        self,
        name: str,
        payload: dict[str, Any] | BaseModel | None = None,
        /,
        *,
        log_path: Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        tool = self.get(name)
        return tool.invoke(payload, log_path=log_path or self.log_path, **kwargs)

    def to_langchain_tools(self, *, category: str | None = None) -> list[BaseTool]:
        return [t.as_langchain_tool() for t in self.list_tools(category=category)]

    def describe_catalog(self, *, category: str | None = None) -> list[dict[str, Any]]:
        """Return machine-readable metadata for all registered tools."""
        return [
            {
                "name": t.name,
                "category": t.category,
                "description": t.description,
                "is_startup": t.is_startup,
                "input_schema": t.input_schema.model_json_schema(),
                "output_schema": t.output_schema.model_json_schema(),
            }
            for t in self.list_tools(category=category)
        ]


DEFAULT_TOOL_REGISTRY = ToolRegistry()


def registered_tool(
    *,
    name: str,
    category: str,
    description: str,
    input_schema: type[BaseModel],
    output_schema: type[ToolOutputBase],
    error_schema: type[ToolError] = ToolError,
    registry: ToolRegistry | None = None,
    is_startup: bool = False,
) -> Callable[[Callable[[Any], Any]], RegisteredTool]:
    """Decorator registering a typed tool into ToolRegistry with uniform logging and provenance."""

    def decorator(func: Callable[[Any], Any]) -> RegisteredTool:
        target_registry = registry if registry is not None else DEFAULT_TOOL_REGISTRY
        tool_obj = RegisteredTool(
            name=name,
            category=category,
            description=description,
            input_schema=input_schema,
            output_schema=output_schema,
            error_schema=error_schema,
            func=func,
            is_startup=is_startup,
        )
        return target_registry.register(tool_obj)

    return decorator


# ---------------------------------------------------------------------------
# Unified bridge for data_foundation.tools.sync_data_foundation
# ---------------------------------------------------------------------------


class SyncDataFoundationInput(BaseModel):
    dataset_dir: str | None = None
    cache_dir: str | None = None
    force_rebuild: bool = False


class SyncDataFoundationOutput(ToolOutputBase):
    status: Literal["skipped_unchanged", "incremental_update", "full_build"]
    cache_dir: str
    normalized_db_path: str
    manifest_path: str
    checked_files: int
    reprocessed_sources: list[str] = Field(default_factory=list)
    skipped_sources: list[str] = Field(default_factory=list)
    removed_sources: list[str] = Field(default_factory=list)
    schema_validation_passed: bool
    media_validation_summary: dict[str, int] = Field(default_factory=dict)
    duration_ms: float
    timestamp: str


@registered_tool(
    name="sync_data_foundation",
    category="foundation",
    description=(
        "Incrementally ingest, schema-validate, and normalize dataset/ into .data_cache/. "
        "Skips unchanged files via SHA-256 manifest fingerprints."
    ),
    input_schema=SyncDataFoundationInput,
    output_schema=SyncDataFoundationOutput,
    is_startup=True,
)
def sync_data_foundation_registered(params: SyncDataFoundationInput) -> SyncDataFoundationOutput:
    cfg = resolve_settings(dataset_dir=params.dataset_dir, cache_dir=params.cache_dir)
    report = sync_dataset(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cfg.cache_dir,
        force_rebuild=params.force_rebuild,
    )
    return SyncDataFoundationOutput(
        **report.model_dump(mode="json"),
        source_ids=dedupe_source_ids(report.reprocessed_sources, report.skipped_sources),
    )
