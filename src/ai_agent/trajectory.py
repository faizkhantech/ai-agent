"""JSONL trajectory logging.

Each run produces one file with one JSON object per line. Every event carries
``run_id``, a monotonically increasing ``seq``, a UTC timestamp and a
``type``. Event types:

    run_start    task, model, tool names, config
    plan         plan text and where it came from (planner | update_plan)
    llm_call     step, stop_reason, latency_ms, usage, text, tool_calls
    tool_call    step, tool_use_id, name, args
    observation  step, tool_use_id, name, output, is_error, latency_ms
    refusal      step, category, explanation
    error        step, message (API failures, protocol problems)
    run_end      status, final_answer, steps, totals

The schema is versioned via ``schema_version`` on ``run_start``.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

SCHEMA_VERSION = 1
EVENT_TYPES = (
    "run_start",
    "plan",
    "llm_call",
    "tool_call",
    "observation",
    "refusal",
    "error",
    "run_end",
)


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


class TrajectoryLogger:
    """Appends events to a JSONL file (or keeps them in memory when path is None)."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        run_id: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.run_id = run_id or new_run_id()
        self.on_event = on_event
        self.path = Path(path) if path is not None else None
        self.events: list[dict[str, Any]] = []
        self._seq = 0
        self._fh: IO[str] | None = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("w", encoding="utf-8")

    def log(self, type: str, **fields: Any) -> dict[str, Any]:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown trajectory event type {type!r}")
        event = {
            "run_id": self.run_id,
            "seq": self._seq,
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "type": type,
            **fields,
        }
        self._seq += 1
        self.events.append(event)
        if self._fh is not None:
            self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        if self.on_event is not None:
            self.on_event(event)
        return event

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> TrajectoryLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_trajectory(path: str | Path) -> list[dict[str, Any]]:
    events = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
    return events


class Stopwatch:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def ms(self) -> float:
        return round((time.perf_counter() - self.start) * 1000, 3)


# ---------------------------------------------------------------------------
# Pretty printing (used by `ai-agent replay`)
# ---------------------------------------------------------------------------


class _Style:
    def __init__(self, color: bool) -> None:
        self.color = color

    def __call__(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text


def _indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in str(text).splitlines() or [""])


def _clip(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    return text[:limit] + f" ...[{len(text) - limit} more chars]"


def format_trajectory(events: list[dict[str, Any]], *, color: bool = False, max_chars: int | None = 600) -> str:
    s = _Style(color)
    out: list[str] = []
    for ev in events:
        kind = ev.get("type")
        if kind == "run_start":
            out.append(s(f"RUN {ev.get('run_id')}", "1"))
            out.append(f"  task:  {ev.get('task')}")
            out.append(f"  model: {ev.get('model')}   max_steps: {ev.get('config', {}).get('max_steps')}")
            out.append(f"  tools: {', '.join(ev.get('tools', []))}")
        elif kind == "plan":
            out.append(s(f"\nPLAN ({ev.get('source')})", "1;35"))
            out.append(_indent(ev.get("plan", "")))
        elif kind == "llm_call":
            usage = ev.get("usage") or {}
            is_plan = ev.get("purpose") == "plan"
            out.append(
                s("\nPLANNER" if is_plan else f"\nSTEP {ev.get('step')}", "1;34")
                + f"  stop={ev.get('stop_reason')}  {ev.get('latency_ms', 0):.0f}ms"
                + f"  tokens in/out={usage.get('input_tokens', 0)}/{usage.get('output_tokens', 0)}"
            )
            if ev.get("text") and not is_plan:
                out.append(s("  thought:", "36"))
                out.append(_indent(_clip(ev["text"], max_chars)))
        elif kind == "tool_call":
            args = json.dumps(ev.get("args"), ensure_ascii=False)
            out.append(s(f"  -> {ev.get('name')}", "33") + f" {_clip(args, max_chars)}")
        elif kind == "observation":
            label = s("  <- error", "31") if ev.get("is_error") else s("  <- ok", "32")
            out.append(f"{label} ({ev.get('latency_ms', 0):.1f}ms)")
            out.append(_indent(_clip(str(ev.get("output", "")), max_chars), "     "))
        elif kind == "refusal":
            out.append(s(f"\nREFUSAL at step {ev.get('step')}: category={ev.get('category')}", "1;31"))
            if ev.get("explanation"):
                out.append(_indent(ev["explanation"]))
        elif kind == "error":
            out.append(s(f"\nERROR at step {ev.get('step')}: {ev.get('message')}", "1;31"))
        elif kind == "run_end":
            totals = ev.get("totals", {})
            out.append(s(f"\nEND status={ev.get('status')}", "1"))
            out.append(
                f"  steps={ev.get('steps')}  tool_calls={totals.get('tool_calls', 0)}"
                f"  tool_errors={totals.get('tool_errors', 0)}"
                f"  tokens in/out={totals.get('input_tokens', 0)}/{totals.get('output_tokens', 0)}"
                f"  duration={totals.get('duration_ms', 0) / 1000:.2f}s"
            )
            if ev.get("error"):
                out.append(f"  reason: {ev['error']}")
            if ev.get("final_answer"):
                out.append(s("  answer:", "1;32"))
                out.append(_indent(ev["final_answer"]))
    return "\n".join(out)
