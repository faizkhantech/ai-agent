# ai-agent

An LLM agent that plans, calls tools and completes multi-step tasks, built around an explicit
**plan → act → observe** loop. Every step of every run is written to a JSONL trajectory, and a small
eval harness runs task suites against the agent and scores the results.

- **Explicit loop.** A planner call writes a numbered plan; the agent then alternates model turns
  (act) with tool execution (observe) until the model answers or `max_steps` is reached. The model
  can revise the plan mid-run with `update_plan`.
- **Tools.** Calculator (AST-based, no `eval`), file read/write/list confined to a sandbox workspace,
  and `web_fetch` restricted to a domain allowlist (redirects are re-checked).
- **MCP.** Connect any [Model Context Protocol](https://modelcontextprotocol.io) server over stdio;
  its tools are listed, namespaced and exposed to the model next to the built-ins.
- **Trajectories.** Plan, model text, tool calls, arguments, observations, latencies, token usage,
  refusals and errors, one JSON event per line. `ai-agent replay` pretty-prints them.
- **Evaluation.** `ai-agent eval tasks.jsonl` runs each task in a fresh workspace and scores it with
  `exact`, `contains`, `regex` or Python checkers, then prints a table and the pass rate.
- **Offline mode.** A deterministic scripted backend drives the same loop without an API key; the
  test suite and the demos below use it.

## Architecture

```mermaid
flowchart LR
    T[Task] --> P[Planner call<br/>no tools]
    P -->|plan| A[Act: model call<br/>tools offered]
    A -->|stop_reason = tool_use| X[Execute every tool_use block]
    X -->|all tool_results in one user message| A
    A -->|end_turn| F[Final answer]
    A -->|refusal / max_tokens / API error| S[Stop with status]
    A -.->|step > max_steps| S
    X --- R[(Tool registry)]
    R --- B[Built-ins:<br/>calculator, files, web_fetch]
    R --- M[MCP adapter<br/>stdio servers]
    A & X & P -.-> L[[Trajectory JSONL]]
    L --> E[replay / eval]
```

```
src/ai_agent/
  agent.py          the loop: planner step, act/observe, stop conditions, update_plan
  llm.py            AnthropicLLM (Messages API) and ScriptedLLM (deterministic, offline)
  trajectory.py     JSONL logger, loader and pretty printer
  evals.py          task loading, checkers, runner, summary table
  cli.py            ai-agent run | replay | eval | tools
  tools/
    base.py         Tool, ToolRegistry (JSON Schema validation, errors -> observations)
    calculator.py   safe arithmetic
    files.py        sandboxed read_file / write_file / list_files
    web.py          allowlisted web_fetch
    mcp_client.py   MCP stdio client adapter
```

### How the loop talks to the model

The act loop follows the Messages API tool-use protocol exactly:

1. Call `client.messages.create(model, max_tokens=16000, system, tools, messages)`. Tools are sent as
   `{"name", "description", "input_schema"}` with the default (auto) tool choice. No sampling
   parameters are sent.
2. Append `response.content` to the history **unchanged** as the assistant turn.
3. If `stop_reason == "tool_use"`, run every `tool_use` block (inputs are already parsed dicts) and
   send all `tool_result` blocks back in **one** user message. Failed calls are returned with
   `is_error: true` so the model can recover instead of the run crashing.
4. `refusal` ends the run with status `refused` (category and explanation are logged when present);
   `max_tokens` ends it as `truncated`; anything else is a final answer.

Tool failures of every kind (unknown tool, schema-invalid input, handler exception, MCP server error)
are turned into error observations by the registry, so one bad call never takes down a run.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/FaizKhan8957/ai-agent.git
cd ai-agent
uv sync

# Offline demo, no API key needed
uv run ai-agent run "Deposit 1000 at 5% interest compounded yearly. What is the balance after 10 years? Save a short report to report.txt." \
  --backend scripted --script examples/demo_script.json

# Against the real model
export ANTHROPIC_API_KEY=sk-ant-...
uv run ai-agent run "What is the 15th Fibonacci number times 3? Write the working to fib.txt."
```

The default model is `claude-opus-5-5`; override it with `--model`.

## CLI

```
ai-agent run TASK      run the agent on one task
ai-agent replay FILE   pretty-print a trajectory
ai-agent eval FILE     run a JSONL task suite and score it
ai-agent tools         list the tools the agent would see (including MCP tools)
```

Common options for `run` and `eval`:

| Option | Default | Description |
| --- | --- | --- |
| `--backend {anthropic,scripted}` | `anthropic` | LLM backend |
| `--model` | `claude-opus-5-5` | model id for the anthropic backend |
| `--max-steps N` | `10` | act/observe steps before the run is stopped |
| `--no-plan` | off | skip the planner call and the `update_plan` tool |
| `--workspace DIR` | `./workspace` | sandbox root for the file tools |
| `--allow-domain D` | example.com, en.wikipedia.org, docs.python.org, httpbin.org | web_fetch allowlist (repeatable) |
| `--no-web` | off | drop `web_fetch` entirely |
| `--mcp NAME=COMMAND` | | connect an MCP server over stdio (repeatable) |
| `--mcp-config FILE` | | JSON file with an `mcpServers` map |

`run` also accepts `--script` (scripted backend), `--trajectory PATH` or `--runs-dir DIR`
(default `./runs`), `--quiet` (print only the answer) and `--json` (print the run result). It exits
non-zero unless the run completed. `eval` accepts `--only ID`, `--out PATH` and
`--min-pass-rate 0.8`, which makes it usable as a CI gate.

## Trajectory format

One file per run, one event per line. Every event has `run_id`, `seq`, `ts` and `type`.

| type | fields |
| --- | --- |
| `run_start` | `schema_version`, `task`, `model`, `tools`, `tool_sources`, `config` |
| `plan` | `step`, `source` (`planner` or `update_plan`), `plan`, `reason` |
| `llm_call` | `step`, `purpose` (`plan` or `act`), `stop_reason`, `latency_ms`, `usage`, `text`, `tool_calls`, `content_types` |
| `tool_call` | `step`, `tool_use_id`, `name`, `args` |
| `observation` | `step`, `tool_use_id`, `name`, `output`, `is_error`, `latency_ms` |
| `refusal` | `step`, `category`, `explanation` |
| `error` | `step`, `message`, `latency_ms` |
| `run_end` | `status`, `final_answer`, `steps`, `error`, `totals` (tokens, tool calls, tool errors, duration) |

`status` is one of `completed`, `max_steps`, `refused`, `truncated` or `error`.

Excerpt from the demo run:

```json
{"run_id": "20261206T150143-7d4977", "seq": 2, "type": "plan", "step": 0, "source": "planner", "plan": "1. Use calculator to compute 1000 * 1.05 ** 10.\n2. Use write_file to save the result to report.txt.\n3. Use read_file to confirm the report was written.\n4. Report the balance."}
{"run_id": "20261206T150143-7d4977", "seq": 3, "type": "llm_call", "step": 1, "purpose": "act", "stop_reason": "tool_use", "latency_ms": 0.291, "usage": {"input_tokens": 92, "output_tokens": 18}, "text": "I'll compute the balance first.", "tool_calls": [{"id": "toolu_0001", "name": "calculator", "args": {"expression": "1000 * (1 + 0.05) ** 10"}}]}
{"run_id": "20261206T150143-7d4977", "seq": 4, "type": "tool_call", "step": 1, "tool_use_id": "toolu_0001", "name": "calculator", "args": {"expression": "1000 * (1 + 0.05) ** 10"}}
{"run_id": "20261206T150143-7d4977", "seq": 5, "type": "observation", "step": 1, "tool_use_id": "toolu_0001", "name": "calculator", "output": "1628.894626777442", "is_error": false, "latency_ms": 0.574}
{"run_id": "20261206T150143-7d4977", "seq": 15, "type": "run_end", "status": "completed", "final_answer": "After 10 years at 5% compounded yearly, 1000 grows to 1628.89. The report is saved in report.txt.", "steps": 4, "error": null, "totals": {"input_tokens": 1263, "output_tokens": 144, "tool_calls": 4, "tool_errors": 0, "duration_ms": 5.981}}
```

(`ts` omitted above for width.) Replay it:

```
$ uv run ai-agent replay runs/20261206T150143-7d4977.jsonl

PLAN (planner)
    1. Use calculator to compute 1000 * 1.05 ** 10.
    ...
STEP 1  stop=tool_use  0ms  tokens in/out=92/18
  thought:
    I'll compute the balance first.
  -> calculator {"expression": "1000 * (1 + 0.05) ** 10"}
  <- ok (0.6ms)
     1628.894626777442
...
END status=completed
  steps=4  tool_calls=4  tool_errors=0  tokens in/out=1263/144  duration=0.01s
```

`--type tool_call --type observation` filters events; `--full` disables clipping. Because the files are
plain JSONL they load directly into pandas, DuckDB or `jq` for analysis:

```bash
jq -c 'select(.type == "observation" and .is_error) | {name, output}' runs/*.jsonl
```

## Eval harness

A task file is JSONL. Each task has a prompt and a check; it may also seed files into its workspace,
override `max_steps`, and carry a script for the offline backend.

```json
{"id": "arithmetic", "task": "What is 17 * 23 + 4? Reply with the number only.", "check": {"type": "exact", "value": "395"}}
{"id": "count-lines", "task": "How many lines does poem.txt contain?", "files": {"poem.txt": "..."}, "check": {"type": "regex", "value": "\\b4 lines\\b", "flags": "i"}}
{"id": "csv-total", "task": "Add up the amount column in sales.csv and write 'total: <sum>' to summary.txt.", "check": {"type": "contains", "value": "total: 500", "target": "file:summary.txt"}}
{"id": "recover-from-error", "task": "Compute the square root of 1764 using the calculator.", "check": {"type": "python", "callable": "checkers.py:recovered_with_answer", "expected": "42"}}
```

| checker | passes when |
| --- | --- |
| `exact` | the normalized answer equals `value` (case-insensitive unless `case_sensitive`) |
| `contains` | `value` (or every item of a list) occurs in the answer |
| `regex` | `re.search(value, answer)` matches; `flags` may contain `i`, `m`, `s` |
| `python` | `fn(answer, result, task)` returns true, or `(true, reason)`; `callable` is `module:fn` or `file.py:fn` relative to the task file |

`"target": "file:<path>"` checks a file the agent produced in its workspace instead of the answer.
Python checkers get the full `RunResult`, including the event list, so they can grade the trajectory
itself, for example "recovered after a tool error" or "never called web_fetch".

The bundled suite runs offline and includes a deliberately failing task (a loop that hits `max_steps`):

```
$ uv run ai-agent eval examples/tasks.jsonl --backend scripted

id                  result  status     steps  tools  errors  tokens  time   reason
------------------  ------  ---------  -----  -----  ------  ------  -----  ----------------------------------
arithmetic          PASS    completed  2      1      0       461     0.00s  exact match
count-lines         PASS    completed  2      1      0       490     0.00s  matched '4 lines'
csv-total           PASS    completed  4      3      0       968     0.00s  contains ['total: 500']
recover-from-error  PASS    completed  3      2      1       694     0.00s  recovered after 1 tool error(s)
runaway-loop        FAIL    max_steps  3      3      0       618     0.00s  no final answer (status=max_steps)

pass rate: 4/5 (80.0%)   mean steps: 2.8   tool calls: 10 (1 errors)   tokens: 3047 in / 184 out
```

Drop `--backend scripted` to run the same suite against the model. Each eval writes
`runs/eval-<id>/<task>/trajectory.jsonl`, the task workspace, `results.jsonl` and `summary.json`.

## Connecting MCP servers

Any MCP server that speaks stdio works; the adapter uses the official `mcp` Python SDK client
(`stdio_client` + `ClientSession`). On startup it initializes the session, pages through
`tools/list`, and registers each tool as `<server>__<tool>` with the server's JSON Schema. Calls are
validated against that schema before they reach the server, and `isError` results come back to the
model as error observations.

```bash
# one-off, on the command line
uv run ai-agent tools --mcp "demo=uv run python examples/demo_mcp_server.py"

uv run ai-agent run "How many words are in the first paragraph of https://example.com?" \
  --mcp "demo=uv run python examples/demo_mcp_server.py"

# or from a config file in the usual mcpServers layout
uv run ai-agent run "..." --mcp-config examples/mcp_servers.json
```

```json
{
  "mcpServers": {
    "demo": {"command": "uv", "args": ["run", "python", "examples/demo_mcp_server.py"]},
    "tools": {"command": "uv", "args": ["run", "--directory", "/path/to/mcp-tool-server", "mcp-tool-server"]}
  }
}
```

The second entry above connects [mcp-tool-server](https://github.com/FaizKhan8957/mcp-tool-server),
which gives the agent sandboxed files, data, HTTP, SQLite and git tools; replace the path with your
checkout. Several servers can be connected at once, and their tools sit side by side in the registry.

## Using it as a library

```python
from ai_agent import Agent, AgentConfig, AnthropicLLM
from ai_agent.tools import builtin_registry
from ai_agent.tools.mcp_client import MCPClient, MCPServerConfig

registry = builtin_registry("workspace", allowed_domains=["docs.python.org"])
with MCPClient(MCPServerConfig.parse("demo=uv run python examples/demo_mcp_server.py")) as mcp:
    registry.extend(mcp.tools())
    agent = Agent(AnthropicLLM(), registry, AgentConfig(max_steps=8, trajectory_dir="runs"))
    result = agent.run("Reverse the string 'trajectory' and save it to out.txt")

print(result.status, result.final_answer, result.trajectory_path)
```

Custom tools are a name, description, JSON Schema and a function that takes the input dict and returns
a string. Raise `ToolError` for an expected failure; it becomes an `is_error` observation.

## Testing

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The suite runs fully offline against `ScriptedLLM`, which replays canned turns and also checks the
conversation the way the API would (every `tool_use` id answered, all results in one user message), so
loop regressions fail loudly. It covers the loop (parallel calls, tool errors, unknown tools, schema
errors, max steps, refusals, API errors, plan updates), the exact request shape sent to the Messages
API, the sandbox and allowlist rules, the trajectory schema, every checker and the eval CLI, and the
MCP adapter against a real stdio server started in the test (`tests/mcp_server.py`). CI runs the same
suite on Python 3.11 to 3.13 with no API key.

## License

MIT. See [LICENSE](LICENSE).
