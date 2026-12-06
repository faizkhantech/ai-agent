from __future__ import annotations

from typing import Any

import anthropic
import httpx
import pytest
from anthropic.types import Message

from ai_agent import Agent, AgentConfig, AnthropicLLM, ScriptedLLM
from ai_agent.llm import ScriptError


def calc(expr: str) -> dict[str, Any]:
    return {"name": "calculator", "input": {"expression": expr}}


def test_happy_path_plan_act_observe(registry):
    llm = ScriptedLLM(
        [
            {"text": "Computing.", "tool_calls": [calc("6 * 7")]},
            {"text": "The answer is {last_observation}."},
        ],
        plan="1. Use calculator.\n2. Answer.",
    )
    result = Agent(llm, registry).run("What is 6 * 7?")

    assert result.status == "completed"
    assert result.ok
    assert result.final_answer == "The answer is 42."
    assert result.steps == 2
    assert result.tool_calls == 1 and result.tool_errors == 0
    assert result.plan == "1. Use calculator.\n2. Answer."
    # planner request has no tools; act requests offer every tool plus update_plan
    assert llm.requests[0]["tools"] == []
    offered = {t["name"] for t in llm.requests[1]["tools"]}
    assert {"calculator", "read_file", "write_file", "list_files", "update_plan"} <= offered
    # the plan is handed to the acting model in the first user message
    assert "1. Use calculator." in llm.requests[1]["messages"][0]["content"]


def test_assistant_content_is_appended_unchanged(registry):
    llm = ScriptedLLM([{"tool_calls": [calc("1 + 1")]}, {"text": "2"}])
    captured: list[Message] = []
    original_create = llm.create

    def spy(**kwargs):
        response = original_create(**kwargs)
        captured.append(response)
        return response

    llm.create = spy  # type: ignore[method-assign]
    Agent(llm, registry, AgentConfig(plan=False)).run("add")

    second_request = llm.requests[1]["messages"]
    assert second_request[1]["role"] == "assistant"
    assert second_request[1]["content"] is captured[0].content


def test_parallel_tool_calls_return_in_one_user_message(registry):
    llm = ScriptedLLM(
        [
            {"tool_calls": [calc("2 + 2"), calc("3 * 3"), {"name": "list_files", "input": {}}]},
            {"text": "done"},
        ]
    )
    Agent(llm, registry, AgentConfig(plan=False)).run("several things")

    messages = llm.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    results = messages[2]["content"]
    assert len(results) == 3
    assert all(r["type"] == "tool_result" for r in results)
    tool_ids = [b.id for b in messages[1]["content"] if b.type == "tool_use"]
    assert [r["tool_use_id"] for r in results] == tool_ids
    assert [r["content"] for r in results[:2]] == ["4", "9"]


def test_tool_error_is_reported_with_is_error(registry):
    llm = ScriptedLLM(
        [
            {"tool_calls": [calc("1 / 0")]},
            {"tool_calls": [calc("1 / 1")]},
            {"text": "ok"},
        ]
    )
    result = Agent(llm, registry, AgentConfig(plan=False)).run("divide")

    first_results = llm.requests[1]["messages"][2]["content"]
    assert first_results[0]["is_error"] is True
    assert "division by zero" in first_results[0]["content"]
    second_results = llm.requests[2]["messages"][4]["content"]
    assert "is_error" not in second_results[0]
    assert result.tool_errors == 1 and result.tool_calls == 2
    assert result.status == "completed"


def test_unknown_tool_and_bad_arguments_become_errors(registry):
    llm = ScriptedLLM(
        [
            {
                "tool_calls": [
                    {"name": "delete_everything", "input": {}, "allow_unknown": True},
                    {"name": "calculator", "input": {"expr": "1"}},
                ]
            },
            {"text": "gave up"},
        ]
    )
    result = Agent(llm, registry, AgentConfig(plan=False)).run("break things")

    results = llm.requests[1]["messages"][2]["content"]
    assert results[0]["is_error"] and "Unknown tool" in results[0]["content"]
    assert results[1]["is_error"] and "Invalid input for calculator" in results[1]["content"]
    assert result.tool_errors == 2


def test_handler_exception_does_not_crash_the_loop(registry):
    from ai_agent.tools import Tool

    def explode(_args):
        raise RuntimeError("disk on fire")

    registry.register(Tool("explode", "always fails", {"type": "object", "properties": {}}, explode))
    llm = ScriptedLLM([{"tool_calls": [{"name": "explode", "input": {}}]}, {"text": "recovered"}])
    result = Agent(llm, registry, AgentConfig(plan=False)).run("x")
    obs = [e for e in result.events if e["type"] == "observation"][0]
    assert obs["is_error"] and "RuntimeError: disk on fire" in obs["output"]
    assert result.final_answer == "recovered"


def test_max_steps_stops_the_loop(registry):
    llm = ScriptedLLM(
        [{"text": "still looking", "tool_calls": [{"name": "list_files", "input": {}}]}], repeat_last=True
    )
    result = Agent(llm, registry, AgentConfig(max_steps=4, plan=False)).run("loop forever")

    assert result.status == "max_steps"
    assert result.steps == 4
    assert result.tool_calls == 4
    assert len(llm.requests) == 4
    assert result.final_answer is None
    assert result.events[-1]["type"] == "run_end"
    assert result.events[-1]["status"] == "max_steps"


def test_refusal_is_handled(registry):
    llm = ScriptedLLM([{"text": "", "stop_reason": "refusal"}])
    result = Agent(llm, registry, AgentConfig(plan=False)).run("something disallowed")
    assert result.status == "refused"
    assert result.final_answer is None
    assert any(e["type"] == "refusal" for e in result.events)


class _FixedBackend:
    model = "fixed"

    def __init__(self, responses):
        self.responses = list(responses)

    def create(self, *, system, messages, tools):
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _message(**overrides) -> Message:
    data = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "fixed",
        "content": [],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    data.update(overrides)
    return Message.model_validate(data)


def test_refusal_details_are_logged(registry):
    refusal = _message(
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "declined"},
    )
    result = Agent(_FixedBackend([refusal]), registry, AgentConfig(plan=False)).run("x")
    event = next(e for e in result.events if e["type"] == "refusal")
    assert event["category"] == "cyber"
    assert event["explanation"] == "declined"


def test_planner_refusal_stops_before_acting(registry):
    backend = _FixedBackend([_message(stop_reason="refusal")])
    result = Agent(backend, registry).run("x")
    assert result.status == "refused"
    assert result.steps == 0


def test_api_errors_end_the_run_with_error_status(registry):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    backend = _FixedBackend([anthropic.APIConnectionError(request=request)])
    result = Agent(backend, registry, AgentConfig(plan=False)).run("x")
    assert result.status == "error"
    assert "connection error" in result.error
    assert any(e["type"] == "error" for e in result.events)


def test_max_tokens_is_reported_as_truncated(registry):
    backend = _FixedBackend([_message(stop_reason="max_tokens", content=[{"type": "text", "text": "partial"}])])
    result = Agent(backend, registry, AgentConfig(plan=False)).run("x")
    assert result.status == "truncated"
    assert result.final_answer is None
    assert result.events[1]["text"] == "partial"


def test_update_plan_records_a_plan_event(registry):
    llm = ScriptedLLM(
        [
            {"tool_calls": [{"name": "update_plan", "input": {"plan": "1. New plan", "reason": "learned more"}}]},
            {"text": "done"},
        ],
        plan="1. Old plan",
    )
    result = Agent(llm, registry).run("x")
    plans = [e for e in result.events if e["type"] == "plan"]
    assert [p["source"] for p in plans] == ["planner", "update_plan"]
    assert plans[1]["plan"] == "1. New plan"
    assert plans[1]["reason"] == "learned more"
    assert result.plan == "1. New plan"


def test_no_plan_mode_skips_planner_and_update_plan(registry):
    llm = ScriptedLLM([{"text": "hi"}])
    result = Agent(llm, registry, AgentConfig(plan=False)).run("x")
    assert len(llm.requests) == 1
    assert "update_plan" not in {t["name"] for t in llm.requests[0]["tools"]}
    assert not [e for e in result.events if e["type"] == "plan"]


def test_scripted_backend_catches_protocol_violations():
    llm = ScriptedLLM([{"tool_calls": [calc("1")]}, {"text": "x"}])
    first = llm.create(system="s", messages=[{"role": "user", "content": "q"}], tools=[{"name": "calculator"}])
    bad_history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": "forgot the tool results"},
    ]
    with pytest.raises(ScriptError):
        llm.create(system="s", messages=bad_history, tools=[{"name": "calculator"}])


def test_anthropic_backend_sends_only_supported_parameters():
    calls: list[dict[str, Any]] = []

    class FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return _message(content=[{"type": "text", "text": "ok"}])

    class FakeClient:
        messages = FakeMessages()

    llm = AnthropicLLM(client=FakeClient())  # type: ignore[arg-type]
    tools = [{"name": "calculator", "description": "d", "input_schema": {"type": "object"}}]
    llm.create(system="sys", messages=[{"role": "user", "content": "hi"}], tools=tools)
    llm.create(system="sys", messages=[{"role": "user", "content": "hi"}], tools=[])

    assert calls[0] == {
        "model": "claude-opus-5-5",
        "max_tokens": 16000,
        "system": "sys",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
    }
    assert "tools" not in calls[1]
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice", "thinking"):
        assert all(forbidden not in c for c in calls)
