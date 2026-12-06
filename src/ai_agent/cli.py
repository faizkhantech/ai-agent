"""Command line interface: run, replay, eval, tools."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ai_agent.agent import Agent, AgentConfig
from ai_agent.evals import format_table, load_tasks, run_eval, summarize, write_results
from ai_agent.llm import DEFAULT_MODEL, AnthropicLLM, LLMBackend, ScriptedLLM
from ai_agent.tools import DEFAULT_ALLOWED_DOMAINS, ToolRegistry, builtin_registry
from ai_agent.tools.mcp_client import MCPClient, MCPConnectionError, MCPServerConfig, load_mcp_config
from ai_agent.trajectory import format_trajectory, load_trajectory, new_run_id


def _use_color(stream: Any, disabled: bool = False) -> bool:
    return not disabled and hasattr(stream, "isatty") and stream.isatty() and "NO_COLOR" not in os.environ


# ---------------------------------------------------------------------------
# shared setup
# ---------------------------------------------------------------------------


def _add_agent_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--backend", choices=["anthropic", "scripted"], default="anthropic", help="LLM backend (default: anthropic)"
    )
    p.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"model id for the anthropic backend (default: {DEFAULT_MODEL})"
    )
    p.add_argument("--max-steps", type=int, default=10, help="maximum act/observe steps (default: 10)")
    p.add_argument("--no-plan", action="store_true", help="skip the planner step")
    _add_tool_options(p)


def _add_tool_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workspace", default="workspace", help="sandbox directory for file tools (default: ./workspace)")
    p.add_argument(
        "--allow-domain",
        action="append",
        metavar="DOMAIN",
        help="domain web_fetch may reach (repeatable). Defaults to " + ", ".join(DEFAULT_ALLOWED_DOMAINS),
    )
    p.add_argument("--no-web", action="store_true", help="disable the web_fetch tool")
    p.add_argument(
        "--mcp",
        action="append",
        default=[],
        metavar="NAME=COMMAND",
        help="connect an MCP server over stdio, e.g. --mcp 'tools=uv run server.py' (repeatable)",
    )
    p.add_argument("--mcp-config", metavar="FILE", help='JSON file with {"mcpServers": {name: {command, args, env}}}')


def _mcp_configs(args: argparse.Namespace) -> list[MCPServerConfig]:
    configs = [MCPServerConfig.parse(spec) for spec in args.mcp]
    if args.mcp_config:
        configs.extend(load_mcp_config(args.mcp_config))
    return configs


def _build_registry(args: argparse.Namespace, workspace: str | Path, stack: ExitStack) -> ToolRegistry:
    registry = builtin_registry(
        workspace,
        allowed_domains=args.allow_domain or DEFAULT_ALLOWED_DOMAINS,
        enable_web=not args.no_web,
    )
    for config in _mcp_configs(args):
        client = stack.enter_context(MCPClient(config))
        registry.extend(client.tools())
    return registry


def _warn_if_no_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        print(
            "warning: ANTHROPIC_API_KEY is not set; requests will fail unless other credentials are configured.\n"
            "         Use --backend scripted to run offline.",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    if args.backend == "scripted":
        if not args.script:
            print("error: --backend scripted needs --script FILE", file=sys.stderr)
            return 2
        llm: LLMBackend = ScriptedLLM.from_file(args.script)
    else:
        _warn_if_no_key()
        llm = AnthropicLLM(args.model)

    run_id = new_run_id()
    trajectory = Path(args.trajectory) if args.trajectory else Path(args.runs_dir) / f"{run_id}.jsonl"
    color = _use_color(sys.stdout, args.no_color)

    def show(event: dict[str, Any]) -> None:
        if not args.quiet and event["type"] != "run_end":
            print(format_trajectory([event], color=color), flush=True)

    with ExitStack() as stack:
        registry = _build_registry(args, args.workspace, stack)
        agent = Agent(llm, registry, AgentConfig(max_steps=args.max_steps, plan=not args.no_plan))
        result = agent.run(args.task, trajectory_path=trajectory, run_id=run_id, on_event=show)

    if args.json:
        payload = {k: v for k, v in result.__dict__.items() if k != "events"}
        print(json.dumps(payload, indent=2))
    else:
        if not args.quiet:
            print(format_trajectory([result.events[-1]], color=color))
            print(f"\ntrajectory: {result.trajectory_path}")
        elif result.final_answer:
            print(result.final_answer)
    return 0 if result.ok else 1


def cmd_replay(args: argparse.Namespace) -> int:
    events = load_trajectory(args.file)
    if args.type:
        events = [e for e in events if e.get("type") in args.type]
    print(format_trajectory(events, color=_use_color(sys.stdout, args.no_color), max_chars=None if args.full else 600))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    tasks_path = Path(args.tasks)
    tasks = load_tasks(tasks_path)
    if args.only:
        tasks = [t for t in tasks if t["id"] in set(args.only)]
    runs_dir = Path(args.runs_dir) / f"eval-{new_run_id()}"

    with ExitStack() as stack:
        mcp_tools = []
        for config in _mcp_configs(args):
            mcp_tools.extend(stack.enter_context(MCPClient(config)).tools())

        def make_agent(task: dict[str, Any], workspace: Path) -> Agent:
            if args.backend == "scripted":
                if "script" not in task:
                    raise SystemExit(f"error: task {task['id']!r} has no 'script'; required for --backend scripted")
                llm: LLMBackend = ScriptedLLM.from_dict(task["script"])
            else:
                llm = AnthropicLLM(args.model)
            registry = builtin_registry(
                workspace,
                allowed_domains=args.allow_domain or DEFAULT_ALLOWED_DOMAINS,
                enable_web=not args.no_web,
            )
            registry.extend(mcp_tools)
            config = AgentConfig(max_steps=task.get("max_steps", args.max_steps), plan=not args.no_plan)
            return Agent(llm, registry, config)

        def progress(r: Any) -> None:
            print(
                f"  {'PASS' if r.passed else 'FAIL'}  {r.id}  ({r.status}, {r.steps} steps)",
                file=sys.stderr,
                flush=True,
            )

        if args.backend == "anthropic":
            _warn_if_no_key()
        print(f"running {len(tasks)} task(s) -> {runs_dir}", file=sys.stderr)
        results = run_eval(tasks, make_agent, runs_dir=runs_dir, base_dir=tasks_path.parent, on_result=progress)

    print()
    print(format_table(results))
    out = Path(args.out) if args.out else runs_dir / "results.jsonl"
    write_results(results, out)
    (runs_dir / "summary.json").write_text(json.dumps(summarize(results), indent=2) + "\n", encoding="utf-8")
    print(f"\nresults: {out}")
    summary = summarize(results)
    if args.min_pass_rate is not None and summary["pass_rate"] < args.min_pass_rate:
        return 1
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    with ExitStack() as stack:
        registry = _build_registry(args, args.workspace, stack)
        for name in sorted(registry.tools):
            tool = registry.tools[name]
            print(f"{name}  [{tool.source}]")
            print(f"    {tool.description}")
            if args.schema:
                print("    " + json.dumps(tool.input_schema))
    return 0


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-agent", description="LLM agent with a plan / act / observe loop.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run the agent on a task")
    p.add_argument("task", help="the task to complete")
    _add_agent_options(p)
    p.add_argument("--script", help="scripted backend: JSON file with {plan, turns}")
    p.add_argument("--runs-dir", default="runs", help="where trajectories are written (default: ./runs)")
    p.add_argument("--trajectory", help="explicit trajectory output path")
    p.add_argument("--quiet", "-q", action="store_true", help="print only the final answer")
    p.add_argument("--json", action="store_true", help="print the run result as JSON")
    p.add_argument("--no-color", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("replay", help="pretty-print a trajectory file")
    p.add_argument("file")
    p.add_argument("--full", action="store_true", help="do not clip long text")
    p.add_argument("--type", action="append", help="only show events of this type (repeatable)")
    p.add_argument("--no-color", action="store_true")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("eval", help="run tasks from a JSONL file and score them")
    p.add_argument("tasks", help="JSONL task file")
    _add_agent_options(p)
    p.add_argument("--runs-dir", default="runs", help="parent directory for eval output (default: ./runs)")
    p.add_argument("--out", help="results JSONL path (default: <eval dir>/results.jsonl)")
    p.add_argument("--only", action="append", metavar="ID", help="run only these task ids (repeatable)")
    p.add_argument("--min-pass-rate", type=float, help="exit non-zero if the pass rate is below this (0-1)")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("tools", help="list the tools the agent would see")
    _add_tool_options(p)
    p.add_argument("--schema", action="store_true", help="print input schemas")
    p.set_defaults(func=cmd_tools)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, MCPConnectionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
