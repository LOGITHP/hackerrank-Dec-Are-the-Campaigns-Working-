"""Complete Typed Tool Registry across all 9 categories plus Data Foundation startup bridge."""

from __future__ import annotations

from langchain_core.tools import BaseTool

# Import all 9 tool modules so @registered_tool populates DEFAULT_TOOL_REGISTRY in deterministic order.
from src.tools import (
    ad_tools,
    analytics_tools,
    decision_tools,
    delivery_tools,
    experiment_tools,
    media_tools,
    report_tools,
    request_tools,
    scope_tools,
)
from src.tools.tool_registry import (
    DEFAULT_TOOL_REGISTRY,
    SPEC_TOOL_NAMES_BY_CATEGORY,
    RegisteredTool,
    ToolError,
    ToolExecutionLogEntry,
    ToolOutputBase,
    ToolRegistry,
    registered_tool,
)


def get_default_registry() -> ToolRegistry:
    """Return the unified ToolRegistry populated with all 82 spec tools + sync_data_foundation."""
    return DEFAULT_TOOL_REGISTRY


def get_startup_tools() -> list[RegisteredTool]:
    """Return startup tools (including sync_data_foundation) for orchestrator initialization."""
    return DEFAULT_TOOL_REGISTRY.get_startup_tools()


def to_langchain_tools(*, category: str | None = None) -> list[BaseTool]:
    """Export registered tools as LangChain StructuredTool callables for LangGraph binding."""
    return DEFAULT_TOOL_REGISTRY.to_langchain_tools(category=category)


__all__ = [
    "DEFAULT_TOOL_REGISTRY",
    "SPEC_TOOL_NAMES_BY_CATEGORY",
    "RegisteredTool",
    "ToolError",
    "ToolExecutionLogEntry",
    "ToolOutputBase",
    "ToolRegistry",
    "ad_tools",
    "analytics_tools",
    "decision_tools",
    "delivery_tools",
    "experiment_tools",
    "get_default_registry",
    "get_startup_tools",
    "media_tools",
    "registered_tool",
    "report_tools",
    "request_tools",
    "scope_tools",
    "to_langchain_tools",
]
