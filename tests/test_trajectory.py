from __future__ import annotations

import json

import pytest

from ai_agent import Agent, AgentConfig, ScriptedLLM, TrajectoryLogger, load_trajectory
from ai_agent.cli import main
from ai_agent.trajectory import EVENT_TYPES, SCHEMA_VERSION, format_trajectory

REQUIRED_FIELDS = {
    "run_start": {"schema_version", "task", "model", "tools", "config"},
    "plan": {"step", "source", "plan"},
    "llm_call": {"step", "purpose", "stop_reason", "latency_ms", "usage", "text", "tool_calls"},
    "tool_call": {"step", "tool_use_id", "name", "args"},
    "observation": {"step", "tool_use_id", "name", "output", "is_error", "latency_ms"},
    "run_end": {"status", "final_answer", "steps", "totals"},
}


@pytest.fixture
def trajectory_file(tmp_path, registry):
    llm = ScriptedLLM(
        [
            {"text": "Let me compute.", "tool_calls": [{"name": "calculator", "input": {"expression": "2 + 3"}}]},
            {"tool_calls": [{"name": "read_file", "input": {"path": "missing.txt"}}]},
            {"text": "The answer is 5."},
        ],
        plan="1. calculate\n2. answer",
    )
    path = tmp_path / "runs" / "t.jsonl"
    Agent(llm, registry).run("What is 2 + 3?", trajectory_path=path, run_id="run-1")
    return path


def test_every_line_is_a_json_event(trajectory_file):
    lines = trajectory_file.read_text().splitlines()
    events = [json.loads(line) for line in lines]
    assert len(events) == len(lines)
    assert [e["seq"] for e in events] == list(range(len(events)))
    assert {e["run_id"] for e in events} == {"run-1"}
    for event in events:
        assert event["type"] in EVENT_TYPES
        assert "ts" in event
        assert REQUIRED_FIELDS.get(event["type"], set()) <= event.keys(), event["type"]


def test_trajectory_captures_the_run(trajectory_file):
    events = load_trajectory(trajectory_file)
    types = [e["type"] for e in events]
    assert types[0] == "run_start" and types[-1] == "run_end"
    assert events[0]["schema_version"] == SCHEMA_VERSION

    planner = events[1]
    assert planner["type"] == "llm_call" and planner["purpose"] == "plan"
    assert events[2]["type"] == "plan" and events[2]["source"] == "planner"

    calls = [e for e in events if e["type"] == "tool_call"]
    assert [c["name"] for c in calls] == ["calculator", "read_file"]
    assert calls[0]["args"] == {"expression": "2 + 3"}

    observations = [e for e in events if e["type"] == "observation"]
    assert observations[0]["output"] == "5" and observations[0]["is_error"] is False
    assert observations[1]["is_error"] is True
    # tool calls and observations pair up by id
    assert [c["tool_use_id"] for c in calls] == [o["tool_use_id"] for o in observations]

    llm_calls = [e for e in events if e["type"] == "llm_call" and e["purpose"] == "act"]
    assert [e["step"] for e in llm_calls] == [1, 2, 3]
    assert llm_calls[0]["text"] == "Let me compute."
    assert all(e["usage"]["input_tokens"] > 0 for e in llm_calls)

    end = events[-1]
    assert end["status"] == "completed"
    assert end["final_answer"] == "The answer is 5."
    assert end["totals"]["tool_calls"] == 2
    assert end["totals"]["tool_errors"] == 1
    assert end["totals"]["input_tokens"] == sum(e["usage"]["input_tokens"] for e in events if e["type"] == "llm_call")


def test_in_memory_logger_and_unknown_type():
    log = TrajectoryLogger()
    log.log("error", step=0, message="x")
    assert log.events[0]["message"] == "x"
    with pytest.raises(ValueError):
        log.log("bogus")


def test_load_reports_bad_lines(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"type": "run_start"}\nnot json\n')
    with pytest.raises(ValueError, match=":2:"):
        load_trajectory(path)


def test_format_trajectory(trajectory_file):
    text = format_trajectory(load_trajectory(trajectory_file))
    assert "PLAN (planner)" in text
    assert "-> calculator" in text
    assert "<- error" in text
    assert "END status=completed" in text
    assert "\033[" not in text


def test_replay_command(trajectory_file, capsys):
    assert main(["replay", str(trajectory_file), "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "RUN run-1" in out and "The answer is 5." in out

    assert main(["replay", str(trajectory_file), "--type", "tool_call", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "-> calculator" in out and "RUN" not in out


def test_run_command_with_scripted_backend(tmp_path, capsys):
    script = tmp_path / "script.json"
    script.write_text(
        json.dumps(
            {
                "plan": "1. write\n2. answer",
                "turns": [
                    {"tool_calls": [{"name": "write_file", "input": {"path": "out.txt", "content": "hi"}}]},
                    {"text": "Saved."},
                ],
            }
        )
    )
    trajectory = tmp_path / "run.jsonl"
    code = main(
        [
            "run",
            "write hi to out.txt",
            "--backend",
            "scripted",
            "--script",
            str(script),
            "--workspace",
            str(tmp_path / "ws"),
            "--trajectory",
            str(trajectory),
            "--no-web",
            "--no-color",
        ]
    )
    assert code == 0
    assert (tmp_path / "ws" / "out.txt").read_text() == "hi"
    assert "Saved." in capsys.readouterr().out
    assert load_trajectory(trajectory)[-1]["status"] == "completed"


def test_run_command_exit_code_on_max_steps(tmp_path):
    script = tmp_path / "script.json"
    script.write_text(
        json.dumps({"repeat_last": True, "turns": [{"tool_calls": [{"name": "list_files", "input": {}}]}]})
    )
    code = main(
        [
            "run",
            "loop",
            "--backend",
            "scripted",
            "--script",
            str(script),
            "--workspace",
            str(tmp_path / "ws"),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--max-steps",
            "2",
            "--quiet",
        ]
    )
    assert code == 1
    (trajectory,) = (tmp_path / "runs").glob("*.jsonl")
    assert load_trajectory(trajectory)[-1]["status"] == "max_steps"


def test_agent_config_trajectory_dir(tmp_path, registry):
    agent = Agent(ScriptedLLM([{"text": "ok"}]), registry, AgentConfig(plan=False, trajectory_dir=tmp_path / "t"))
    result = agent.run("x")
    assert result.trajectory_path is not None
    assert load_trajectory(result.trajectory_path)[-1]["final_answer"] == "ok"
