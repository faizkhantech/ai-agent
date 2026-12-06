"""Tool abstraction and registry.

A tool is a name, a description, a JSON schema for its input and a handler
that takes the parsed input dict and returns a string observation. Handlers
signal failure by raising; the registry turns any exception into an error
result so the loop can hand it back to the model instead of crashing.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import jsonschema

Handler = Callable[[dict[str, Any]], str]

# Tool names accepted by the Messages API.
_VALID_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

MAX_OBSERVATION_CHARS = 20_000


class ToolError(Exception):
    """Raised by a tool handler for an expected, user-facing failure."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Handler
    source: str = "builtin"

    def __post_init__(self) -> None:
        if not _VALID_NAME.match(self.name):
            raise ValueError(f"invalid tool name {self.name!r}: must match {_VALID_NAME.pattern}")

    def spec(self) -> dict[str, Any]:
        """The tool definition in the shape the Messages API expects."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass
class ToolResult:
    output: str
    is_error: bool = False
    latency_ms: float = 0.0


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)
    max_observation_chars: int = MAX_OBSERVATION_CHARS

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        if tool.name in self.tools and not replace:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self.tools[tool.name] = tool
        return tool

    def extend(self, tools: Iterable[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def names(self) -> list[str]:
        return list(self.tools)

    def specs(self) -> list[dict[str, Any]]:
        # Keep the order stable so the request prefix stays cache friendly.
        return [self.tools[name].spec() for name in sorted(self.tools)]

    def __contains__(self, name: object) -> bool:
        return name in self.tools

    def __len__(self) -> int:
        return len(self.tools)

    def execute(self, name: str, args: Any) -> ToolResult:
        """Validate the input and run the tool. Never raises."""
        start = time.perf_counter()

        def done(output: str, is_error: bool) -> ToolResult:
            return ToolResult(
                output=self._truncate(output),
                is_error=is_error,
                latency_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        tool = self.tools.get(name)
        if tool is None:
            available = ", ".join(sorted(self.tools)) or "none"
            return done(f"Unknown tool {name!r}. Available tools: {available}", True)
        if not isinstance(args, dict):
            return done(f"Tool input must be a JSON object, got {type(args).__name__}", True)
        try:
            jsonschema.validate(args, tool.input_schema)
        except jsonschema.ValidationError as exc:
            path = "/".join(str(p) for p in exc.absolute_path) or "<root>"
            return done(f"Invalid input for {name} at {path}: {exc.message}", True)

        try:
            output = tool.handler(args)
        except ToolError as exc:
            return done(str(exc), True)
        except Exception as exc:  # noqa: BLE001 - any handler failure becomes an observation
            return done(f"{type(exc).__name__}: {exc}", True)
        if not isinstance(output, str):
            output = str(output)
        return done(output, False)

    def _truncate(self, text: str) -> str:
        limit = self.max_observation_chars
        if len(text) <= limit:
            return text
        dropped = len(text) - limit
        return f"{text[:limit]}\n...[truncated {dropped} characters]"
