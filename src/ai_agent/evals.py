"""A small evaluation harness: run tasks from a JSONL file and score the results.

Task format (one JSON object per line)::

    {
      "id": "multiply",
      "task": "What is 17 * 23?",
      "check": {"type": "contains", "value": "391"},
      "max_steps": 5,                       # optional
      "files": {"notes.txt": "..."},        # optional, seeded into the task workspace
      "script": {"plan": "...", "turns": [...]}  # optional, used by the scripted backend
    }

Checkers:
    exact     normalized string equality (case-insensitive unless "case_sensitive": true)
    contains  substring, or every substring when "value" is a list
    regex     re.search with optional "flags": "i", "m", "s"
    python    "callable": "module:function" or "path/to/file.py:function"; called as
              fn(answer, result, task) and returns bool or (bool, reason)

By default a checker looks at the final answer. Set "target": "file:<path>" to
check a file in the task workspace instead, e.g. something the agent wrote.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ai_agent.agent import Agent, RunResult


@dataclass
class CheckResult:
    passed: bool
    reason: str


@dataclass
class TaskResult:
    id: str
    passed: bool
    reason: str
    status: str
    steps: int
    tool_calls: int
    tool_errors: int
    input_tokens: int
    output_tokens: int
    duration_ms: float
    final_answer: str | None
    trajectory_path: str | None


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    tasks = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            for key in ("task", "check"):
                if key not in task:
                    raise ValueError(f"{path}:{lineno}: missing required key {key!r}")
            task.setdefault("id", f"task-{lineno}")
            if task["id"] in seen:
                raise ValueError(f"{path}:{lineno}: duplicate task id {task['id']!r}")
            seen.add(task["id"])
            tasks.append(task)
    return tasks


# ---------------------------------------------------------------------------
# Checkers
# ---------------------------------------------------------------------------


def _normalize(text: str, case_sensitive: bool) -> str:
    text = " ".join(text.split())
    return text if case_sensitive else text.lower()


def _check_exact(target: str, check: dict[str, Any]) -> CheckResult:
    cs = bool(check.get("case_sensitive", False))
    expected = str(check["value"])
    ok = _normalize(target, cs) == _normalize(expected, cs)
    return CheckResult(ok, "exact match" if ok else f"expected {expected!r}, got {_short(target)!r}")


def _check_contains(target: str, check: dict[str, Any]) -> CheckResult:
    cs = bool(check.get("case_sensitive", False))
    values = check["value"] if isinstance(check["value"], list) else [check["value"]]
    haystack = target if cs else target.lower()
    missing = [v for v in values if (str(v) if cs else str(v).lower()) not in haystack]
    if missing:
        return CheckResult(False, f"missing {missing!r}")
    return CheckResult(True, f"contains {values!r}")


def _check_regex(target: str, check: dict[str, Any]) -> CheckResult:
    flags = 0
    for ch in check.get("flags", ""):
        flags |= {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}[ch]
    pattern = check["value"] if "value" in check else check["pattern"]
    match = re.search(pattern, target, flags)
    if match:
        return CheckResult(True, f"matched {match.group(0)!r}")
    return CheckResult(False, f"no match for /{pattern}/")


def resolve_callable(spec: str, base_dir: Path | None = None) -> Callable[..., Any]:
    target, sep, attr = spec.rpartition(":")
    if not sep or not target or not attr:
        raise ValueError(f"callable must look like 'module:function' or 'file.py:function', got {spec!r}")
    if target.endswith(".py"):
        path = Path(target)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        module_spec = importlib.util.spec_from_file_location(f"_eval_checker_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"cannot load checker module from {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    fn = getattr(module, attr)
    if not callable(fn):
        raise ValueError(f"{spec} is not callable")
    return fn


def _check_python(
    target: str, check: dict[str, Any], result: RunResult, task: dict[str, Any], base_dir: Path | None
) -> CheckResult:
    fn = check.get("fn") or resolve_callable(check["callable"], base_dir)
    outcome = fn(target, result, task)
    if isinstance(outcome, tuple):
        passed, reason = outcome
        return CheckResult(bool(passed), str(reason))
    return CheckResult(bool(outcome), f"{check.get('callable', 'checker')} returned {bool(outcome)}")


CHECKERS = {"exact": _check_exact, "contains": _check_contains, "regex": _check_regex}


def score(
    task: dict[str, Any],
    result: RunResult,
    *,
    workspace: Path | None = None,
    base_dir: Path | None = None,
) -> CheckResult:
    check = task["check"]
    target_spec = check.get("target", "answer")
    if target_spec == "answer":
        if result.final_answer is None:
            return CheckResult(False, f"no final answer (status={result.status})")
        target = result.final_answer
    elif target_spec.startswith("file:"):
        if workspace is None:
            return CheckResult(False, "file target needs a workspace")
        path = workspace / target_spec.removeprefix("file:")
        if not path.is_file():
            return CheckResult(False, f"{target_spec} was not created")
        target = path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"unknown check target {target_spec!r}")

    kind = check.get("type")
    try:
        if kind == "python":
            return _check_python(target, check, result, task, base_dir)
        if kind not in CHECKERS:
            raise ValueError(f"unknown checker type {kind!r}")
        return CHECKERS[kind](target, check)
    except Exception as exc:  # a broken checker fails the task rather than the whole eval
        return CheckResult(False, f"checker error: {type(exc).__name__}: {exc}")


def _short(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

AgentFactory = Callable[[dict[str, Any], Path], Agent]


def run_eval(
    tasks: list[dict[str, Any]],
    make_agent: AgentFactory,
    *,
    runs_dir: str | Path,
    base_dir: Path | None = None,
    on_result: Callable[[TaskResult], None] | None = None,
) -> list[TaskResult]:
    """Run each task with a fresh agent and workspace, and score it."""
    runs_dir = Path(runs_dir)
    results = []
    for task in tasks:
        task_dir = runs_dir / task["id"]
        workspace = task_dir / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        for rel, content in (task.get("files") or {}).items():
            dest = workspace / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        agent = make_agent(task, workspace)
        run = agent.run(task["task"], trajectory_path=task_dir / "trajectory.jsonl")
        check = score(task, run, workspace=workspace, base_dir=base_dir)
        task_result = TaskResult(
            id=task["id"],
            passed=check.passed,
            reason=check.reason,
            status=run.status,
            steps=run.steps,
            tool_calls=run.tool_calls,
            tool_errors=run.tool_errors,
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            duration_ms=run.duration_ms,
            final_answer=run.final_answer,
            trajectory_path=run.trajectory_path,
        )
        results.append(task_result)
        if on_result is not None:
            on_result(task_result)
    return results


def summarize(results: list[TaskResult]) -> dict[str, Any]:
    n = len(results)
    passed = sum(r.passed for r in results)
    return {
        "tasks": n,
        "passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "mean_steps": sum(r.steps for r in results) / n if n else 0.0,
        "tool_calls": sum(r.tool_calls for r in results),
        "tool_errors": sum(r.tool_errors for r in results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "statuses": {s: sum(r.status == s for r in results) for s in sorted({r.status for r in results})},
    }


def format_table(results: list[TaskResult]) -> str:
    headers = ["id", "result", "status", "steps", "tools", "errors", "tokens", "time", "reason"]
    rows = [
        [
            r.id,
            "PASS" if r.passed else "FAIL",
            r.status,
            str(r.steps),
            str(r.tool_calls),
            str(r.tool_errors),
            str(r.input_tokens + r.output_tokens),
            f"{r.duration_ms / 1000:.2f}s",
            _short(r.reason, 50),
        ]
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) if rows else len(h) for i, h in enumerate(headers)]

    def line(cells: list[str]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)).rstrip()

    out = [line(headers), line(["-" * w for w in widths])]
    out.extend(line(row) for row in rows)
    summary = summarize(results)
    out.append("")
    out.append(
        f"pass rate: {summary['passed']}/{summary['tasks']} ({summary['pass_rate']:.1%})"
        f"   mean steps: {summary['mean_steps']:.1f}"
        f"   tool calls: {summary['tool_calls']} ({summary['tool_errors']} errors)"
        f"   tokens: {summary['input_tokens']} in / {summary['output_tokens']} out"
    )
    return "\n".join(out)


def write_results(results: list[TaskResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
