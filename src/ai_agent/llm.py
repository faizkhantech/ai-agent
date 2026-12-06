"""LLM backends.

Both backends return ``anthropic.types.Message`` objects, so the agent loop
has a single code path whether it talks to the real API or to a script.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import anthropic
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MAX_TOKENS = 16000


class LLMConfigurationError(anthropic.AnthropicError):
    """The client could not build a request, usually because no API key is configured."""


class LLMBackend(Protocol):
    model: str

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Message: ...


class AnthropicLLM:
    """Messages API backend. Reads ANTHROPIC_API_KEY from the environment."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.client = client or anthropic.Anthropic()

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Message:
        # Sampling parameters and forced tool_choice are intentionally not sent:
        # the model rejects them, and the default (auto) tool choice is what we want.
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            return self.client.messages.create(**kwargs)
        except TypeError as exc:
            # The SDK raises TypeError when no credentials can be resolved.
            raise LLMConfigurationError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Scripted backend for tests, demos and offline evaluation
# ---------------------------------------------------------------------------


class ScriptError(AssertionError):
    """The conversation sent to the scripted backend broke the API protocol or ran past the script."""


@dataclass
class ScriptedTurn:
    """One canned assistant response.

    ``text`` may contain ``{last_observation}``, which is replaced with the
    content of the most recent tool result. This lets a JSON script echo a
    tool output into its final answer without hard-coding it.
    """

    text: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScriptedTurn:
        unknown = set(data) - {"text", "tool_calls", "stop_reason"}
        if unknown:
            raise ValueError(f"unknown keys in scripted turn: {sorted(unknown)}")
        return cls(
            text=data.get("text"),
            tool_calls=list(data.get("tool_calls", [])),
            stop_reason=data.get("stop_reason"),
        )


TurnSpec = ScriptedTurn | dict[str, Any] | Callable[[list[dict[str, Any]]], "ScriptedTurn | dict[str, Any]"]

DEFAULT_SCRIPTED_PLAN = "1. Use the available tools to work through the task.\n2. Report the final answer."


class ScriptedLLM:
    """Deterministic backend that replays a list of turns.

    Requests that carry no tools are planner requests and receive ``plan``.
    Every other request consumes the next turn. Before answering, the backend
    checks the conversation the way the real API would: tool results must
    answer every tool_use id from the previous assistant turn, all in one user
    message. A violation raises ``ScriptError`` so tests catch loop bugs.
    """

    def __init__(
        self,
        turns: Sequence[TurnSpec],
        *,
        plan: str | None = None,
        model: str = "scripted",
        repeat_last: bool = False,
    ) -> None:
        self.turns = list(turns)
        self.plan = plan if plan is not None else DEFAULT_SCRIPTED_PLAN
        self.model = model
        self.repeat_last = repeat_last
        self.requests: list[dict[str, Any]] = []
        self._cursor = 0
        self._ids = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScriptedLLM:
        return cls(
            [ScriptedTurn.from_dict(t) for t in data.get("turns", [])],
            plan=data.get("plan"),
            repeat_last=bool(data.get("repeat_last", False)),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ScriptedLLM:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- protocol ---------------------------------------------------------

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Message:
        self.requests.append({"system": system, "messages": list(messages), "tools": list(tools)})
        self._check_conversation(messages)
        if not tools:
            return self._message([TextBlock(type="text", text=self.plan)], "end_turn", messages)

        turn = self._next_turn(messages)
        content: list[Any] = []
        if turn.text:
            text = turn.text.replace("{last_observation}", _last_observation(messages))
            content.append(TextBlock(type="text", text=text))
        tool_names = {t["name"] for t in tools}
        for call in turn.tool_calls:
            if call["name"] not in tool_names and not call.get("allow_unknown"):
                # Real models can hallucinate tools too; scripts opt in explicitly.
                raise ScriptError(f"scripted call to {call['name']!r} which was not offered to the model")
            self._ids += 1
            content.append(
                ToolUseBlock(
                    type="tool_use",
                    id=call.get("id") or f"toolu_{self._ids:04d}",
                    name=call["name"],
                    input=call.get("input", {}),
                )
            )
        stop_reason = turn.stop_reason or ("tool_use" if turn.tool_calls else "end_turn")
        return self._message(content, stop_reason, messages)

    def _next_turn(self, messages: list[dict[str, Any]]) -> ScriptedTurn:
        if self._cursor >= len(self.turns):
            if self.repeat_last and self.turns:
                spec = self.turns[-1]
            else:
                raise ScriptError(f"script exhausted after {len(self.turns)} turns")
        else:
            spec = self.turns[self._cursor]
            self._cursor += 1
        if callable(spec):
            spec = spec(messages)
        if isinstance(spec, dict):
            spec = ScriptedTurn.from_dict(spec)
        return spec

    def _message(self, content: list[Any], stop_reason: str, messages: list[dict[str, Any]]) -> Message:
        prompt_chars = len(json.dumps(_jsonable(messages), default=str))
        output_chars = sum(len(getattr(b, "text", "") or json.dumps(getattr(b, "input", {}))) for b in content)
        return Message(
            id=f"msg_scripted_{uuid.uuid4().hex[:12]}",
            type="message",
            role="assistant",
            model=self.model,
            content=content,
            stop_reason=stop_reason,
            stop_sequence=None,
            usage=Usage(input_tokens=max(1, prompt_chars // 4), output_tokens=max(1, output_chars // 4)),
        )

    @staticmethod
    def _check_conversation(messages: list[dict[str, Any]]) -> None:
        if not messages or messages[0]["role"] != "user":
            raise ScriptError("conversation must start with a user message")
        if messages[-1]["role"] != "user":
            raise ScriptError("last message must come from the user")
        for i, msg in enumerate(messages[:-1]):
            if msg["role"] != "assistant":
                continue
            tool_ids = [b.id for b in msg["content"] if getattr(b, "type", None) == "tool_use"]
            if not tool_ids:
                continue
            reply = messages[i + 1]
            content = reply["content"] if isinstance(reply["content"], list) else []
            result_ids = [
                b.get("tool_use_id") for b in content if isinstance(b, dict) and b.get("type") == "tool_result"
            ]
            if reply["role"] != "user" or sorted(result_ids) != sorted(tool_ids):
                raise ScriptError(
                    f"assistant turn {i} requested tools {tool_ids} but the next user message answered {result_ids}"
                )


def _last_observation(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg["role"] != "user" or not isinstance(msg["content"], list):
            continue
        for block in reversed(msg["content"]):
            if isinstance(block, dict) and block.get("type") == "tool_result":
                content = block.get("content", "")
                return content if isinstance(content, str) else json.dumps(content)
    return ""


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value
