from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ai_agent.tools.base import Tool, ToolError, ToolRegistry, ToolResult
from ai_agent.tools.calculator import calculator_tool
from ai_agent.tools.files import Workspace, file_tools
from ai_agent.tools.web import DEFAULT_ALLOWED_DOMAINS, web_fetch_tool

__all__ = [
    "DEFAULT_ALLOWED_DOMAINS",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "Workspace",
    "builtin_registry",
]


def builtin_registry(
    workspace: str | Path = "workspace",
    *,
    allowed_domains: Iterable[str] | None = DEFAULT_ALLOWED_DOMAINS,
    enable_web: bool = True,
) -> ToolRegistry:
    """A registry with the calculator, sandboxed file tools and (optionally) web_fetch."""
    registry = ToolRegistry()
    registry.register(calculator_tool())
    registry.extend(file_tools(Workspace(workspace)))
    if enable_web and allowed_domains:
        registry.register(web_fetch_tool(allowed_domains))
    return registry
