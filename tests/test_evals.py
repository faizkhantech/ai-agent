from __future__ import annotations

import json
import shutil

import pytest

from ai_agent import Agent, AgentConfig, ScriptedLLM
from ai_agent.agent import RunResult
from ai_agent.cli import main
from ai_agent.evals import load_tasks, run_eval, score, summarize
from ai_agent.tools import builtin_registry

from .conftest import ROOT


def _result(answer: str | None, **kw) -> RunResult:
    return RunResult(run_id="r", task="t", status=kw.pop("status", "completed"), final_answer=answer, steps=1, **kw)


@pytest.mark.parametrize(
    ("check", "answer", "passed"),
    [
        ({"type": "exact", "value": "Paris"}, "  paris ", True),
        ({"type": "exact", "value": "Paris", "case_sensitive": True}, "paris", False),
        ({"type": "exact", "value": "42"}, "The answer is 42", False),
        ({"type": "contains", "value": "42"}, "The answer is 42.", True),
        ({"type": "contains", "value": ["red", "blue"]}, "Red and blue", True),
        ({"type": "contains", "value": ["red", "green"]}, "red and blue", False),
        ({"type": "regex", "value": r"^\d{3}$"}, "395", True),
        ({"type": "regex", "value": r"total: \d+", "flags": "i"}, "TOTAL: 12", True),
        ({"type": "regex", "value": r"\bcat\b"}, "concatenate", False),
    ],
)
def test_string_checkers(check, answer, passed):
    assert score({"check": check}, _result(answer)).passed is passed


def test_missing_answer_fails():
    outcome = score({"check": {"type": "contains", "value": "x"}}, _result(None, status="max_steps"))
    assert not outcome.passed and "max_steps" in outcome.reason


def test_python_checker_inline_and_from_file(tmp_path):
    inline = {"check": {"type": "python", "fn": lambda answer, result, task: (answer.isdigit(), "digits")}}
    assert score(inline, _result("123")).passed
    assert not score(inline, _result("abc")).passed

    (tmp_path / "my_checks.py").write_text("def short(answer, result, task):\n    return len(answer) < 5\n")
    task = {"check": {"type": "python", "callable": "my_checks.py:short"}}
    assert score(task, _result("hey"), base_dir=tmp_path).passed
    assert not score(task, _result("much too long"), base_dir=tmp_path).passed


def test_python_checker_from_module():
    task = {"check": {"type": "python", "callable": "os.path:isabs"}}
    # os.path.isabs takes one argument, so this checker is broken and must fail cleanly
    outcome = score(task, _result("/x"))
    assert not outcome.passed and "checker error" in outcome.reason


def test_file_target(tmp_path):
    (tmp_path / "out.txt").write_text("total: 500\n")
    task = {"check": {"type": "contains", "value": "total: 500", "target": "file:out.txt"}}
    assert score(task, _result("whatever"), workspace=tmp_path).passed
    task["check"]["target"] = "file:missing.txt"
    assert not score(task, _result("whatever"), workspace=tmp_path).passed


def test_unknown_checker_fails_the_task():
    outcome = score({"check": {"type": "vibes"}}, _result("x"))
    assert not outcome.passed and "unknown checker" in outcome.reason


def test_load_tasks_validation(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text('# comment\n{"task": "a", "check": {"type": "exact", "value": "1"}}\n\n')
    tasks = load_tasks(path)
    assert tasks[0]["id"] == "task-2"

    path.write_text('{"task": "a"}\n')
    with pytest.raises(ValueError, match="check"):
        load_tasks(path)

    line = '{"id": "x", "task": "a", "check": {"type": "exact", "value": "1"}}\n'
    path.write_text(line * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_tasks(path)


def test_run_eval_end_to_end(tmp_path):
    tasks = [
        {
            "id": "good",
            "task": "2+2",
            "check": {"type": "exact", "value": "4"},
            "script": {
                "turns": [
                    {"tool_calls": [{"name": "calculator", "input": {"expression": "2+2"}}]},
                    {"text": "{last_observation}"},
                ]
            },
        },
        {
            "id": "bad",
            "task": "2+2",
            "check": {"type": "exact", "value": "4"},
            "script": {"turns": [{"text": "5"}]},
        },
        {
            "id": "seeded",
            "task": "read it",
            "files": {"in.txt": "secret-value"},
            "check": {"type": "contains", "value": "secret-value"},
            "script": {
                "turns": [
                    {"tool_calls": [{"name": "read_file", "input": {"path": "in.txt"}}]},
                    {"text": "{last_observation}"},
                ]
            },
        },
    ]

    def make_agent(task, workspace):
        return Agent(
            ScriptedLLM.from_dict(task["script"]),
            builtin_registry(workspace, enable_web=False),
            AgentConfig(plan=False),
        )

    results = run_eval(tasks, make_agent, runs_dir=tmp_path)
    assert [r.passed for r in results] == [True, False, True]
    assert all((tmp_path / r.id / "trajectory.jsonl").exists() for r in results)
    summary = summarize(results)
    assert summary["passed"] == 2 and summary["pass_rate"] == pytest.approx(2 / 3)
    assert summary["statuses"] == {"completed": 3}


def test_eval_command_on_bundled_examples(tmp_path, capsys, monkeypatch):
    # copy the example tasks so relative checker paths resolve the same way they do in the repo
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results.jsonl"
    code = main(["eval", "examples/tasks.jsonl", "--backend", "scripted", "--runs-dir", "runs", "--out", str(out)])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "pass rate: 4/5 (80.0%)" in stdout
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["id"]: r["passed"] for r in rows} == {
        "arithmetic": True,
        "count-lines": True,
        "csv-total": True,
        "recover-from-error": True,
        "runaway-loop": False,
    }
    (eval_dir,) = (tmp_path / "runs").glob("eval-*")
    assert json.loads((eval_dir / "summary.json").read_text())["tasks"] == 5

    assert (
        main(["eval", "examples/tasks.jsonl", "--backend", "scripted", "--runs-dir", "runs", "--min-pass-rate", "0.9"])
        == 1
    )
