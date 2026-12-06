"""Adapter that exposes the tools of an MCP server (over stdio) as agent tools.

The MCP SDK is async while the agent loop is synchronous, so each server
connection lives on its own event loop in a background thread. The thread
holds the stdio transport and ClientSession open for the lifetime of the
adapter; tool calls are submitted to that loop and awaited from the caller's
thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import sys
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import PaginatedRequestParams

from ai_agent.tools.base import Tool, ToolError

_NAME_UNSAFE = re.compile(r"[^a-zA-Z0-9_-]")


@dataclass
class MCPServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None

    @classmethod
    def parse(cls, spec: str) -> MCPServerConfig:
        """Parse a CLI spec of the form ``name=command arg1 arg2``."""
        name, sep, command_line = spec.partition("=")
        if not sep or not name.strip() or not command_line.strip():
            raise ValueError(f"expected NAME=COMMAND [ARGS...], got {spec!r}")
        parts = shlex.split(command_line)
        return cls(name=name.strip(), command=parts[0], args=parts[1:])


def load_mcp_config(path: str | Path) -> list[MCPServerConfig]:
    """Load servers from a JSON file in the common ``{"mcpServers": {...}}`` layout."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    servers = data.get("mcpServers", data)
    configs = []
    for name, entry in servers.items():
        configs.append(
            MCPServerConfig(
                name=name,
                command=entry["command"],
                args=list(entry.get("args", [])),
                env=entry.get("env"),
                cwd=entry.get("cwd"),
            )
        )
    return configs


def tool_name_for(server: str, tool: str) -> str:
    """Namespace a server tool so names from different servers cannot collide."""
    return _NAME_UNSAFE.sub("_", f"{server}__{tool}")[:64]


def render_call_result(result: Any) -> str:
    """Flatten an MCP CallToolResult into a text observation."""
    parts: list[str] = []
    for block in result.content or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource" and getattr(block.resource, "text", None) is not None:
            parts.append(block.resource.text)
        else:
            parts.append(f"[{kind or 'unknown'} content omitted]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return "\n".join(parts)


class MCPConnectionError(RuntimeError):
    """The server process could not be started or did not complete the handshake."""


def _describe(exc: BaseException) -> str:
    # The SDK surfaces failures from inside task groups as exception groups.
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    if isinstance(exc, TimeoutError):
        return "timed out waiting for the server"
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _default_errlog() -> Any:
    """Server stderr goes to ours when it is a real file, otherwise it is discarded."""
    try:
        sys.stderr.fileno()
        return sys.stderr
    except (AttributeError, OSError, ValueError):
        return open(os.devnull, "w")  # noqa: SIM115 - lives as long as the process


class MCPClient:
    """A live connection to one MCP server over stdio."""

    def __init__(self, config: MCPServerConfig, *, timeout: float = 60.0, errlog: Any = None) -> None:
        self.config = config
        self.timeout = timeout
        self.errlog = errlog if errlog is not None else _default_errlog()
        self.server_tools: list[Any] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._ready: Future[None] = Future()
        self._stop: asyncio.Event | None = None

    # lifecycle -----------------------------------------------------------

    def start(self) -> MCPClient:
        self._thread = threading.Thread(target=self._run_loop, name=f"mcp-{self.config.name}", daemon=True)
        self._thread.start()
        try:
            self._ready.result(timeout=self.timeout)
        except BaseException as exc:
            self.close()
            raise MCPConnectionError(
                f"could not connect to MCP server {self.config.name!r} ({self.config.command}): {_describe(exc)}"
            ) from exc
        return self

    def close(self) -> None:
        if self._loop is not None and self._stop is not None and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):  # loop closed between the check and the call
                self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def __enter__(self) -> MCPClient:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001
            if not self._ready.done():
                self._ready.set_exception(exc)
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args,
            env=self.config.env,
            cwd=self.config.cwd,
        )
        try:
            async with (
                stdio_client(params, errlog=self.errlog) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                listing = await session.list_tools()
                tools = list(listing.tools)
                cursor = listing.next_cursor
                while cursor:
                    listing = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                    tools.extend(listing.tools)
                    cursor = listing.next_cursor
                self.server_tools = tools
                self._session = session
                self._ready.set_result(None)
                await self._stop.wait()
        finally:
            self._session = None

    # tools ---------------------------------------------------------------

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if self._session is None or self._loop is None:
            raise ToolError(f"MCP server {self.config.name!r} is not connected")
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(name, arguments), self._loop)
        try:
            result = future.result(timeout=self.timeout)
        except TimeoutError as exc:
            future.cancel()
            raise ToolError(f"MCP tool {name!r} timed out after {self.timeout}s") from exc
        return render_call_result(result), bool(result.is_error)

    def tools(self) -> list[Tool]:
        """Wrap every server tool as an agent Tool."""
        wrapped = []
        for server_tool in self.server_tools:
            wrapped.append(self._wrap(server_tool))
        return wrapped

    def _wrap(self, server_tool: Any) -> Tool:
        remote_name = server_tool.name

        def handler(args: dict[str, Any]) -> str:
            text, is_error = self.call(remote_name, args)
            if is_error:
                raise ToolError(text or f"MCP tool {remote_name!r} reported an error")
            return text

        schema = dict(server_tool.input_schema or {"type": "object", "properties": {}})
        schema.setdefault("type", "object")
        description = server_tool.description or server_tool.title or remote_name
        return Tool(
            name=tool_name_for(self.config.name, remote_name),
            description=f"[MCP server: {self.config.name}] {description}",
            input_schema=schema,
            handler=handler,
            source=f"mcp:{self.config.name}",
        )
