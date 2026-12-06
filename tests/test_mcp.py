from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from ai_agent import Agent, AgentConfig, ScriptedLLM
from ai_agent.cli import main
from ai_agent.tools import ToolError
from ai_agent.tools.mcp_client import MCPClient, MCPConnectionError, MCPServerConfig, load_mcp_config, tool_name_for

SERVER = Path(__file__).with_name("mcp_server.py")


@pytest.fixture(scope="module")
def mcp_client(tmp_path_factory):
    config = MCPServerConfig(name="test", command=sys.executable, args=[str(SERVER)])
    errlog = (tmp_path_factory.mktemp("mcp") / "server.log").open("w")
    with MCPClient(config, timeout=30, errlog=errlog) as client:
        yield client
    errlog.close()


def test_lists_server_tools_with_namespaced_names(mcp_client):
    tools = {t.name: t for t in mcp_client.tools()}
    assert set(tools) == {"test__add", "test__shout", "test__fail"}
    add = tools["test__add"]
    assert add.source == "mcp:test"
    assert "Add two integers" in add.description
    assert add.input_schema["required"] == ["a", "b"]
    assert add.spec().keys() == {"name", "description", "input_schema"}


def test_calls_tools(mcp_client):
    assert mcp_client.call("add", {"a": 2, "b": 40}) == ("42", False)
    text, is_error = mcp_client.call("fail", {"reason": "nope"})
    assert is_error


def test_server_errors_become_error_observations(mcp_client):
    tools = {t.name: t for t in mcp_client.tools()}
    with pytest.raises(ToolError):
        tools["test__fail"].handler({"reason": "nope"})


def test_agent_uses_mcp_tools(mcp_client, registry):
    registry.extend(mcp_client.tools())
    llm = ScriptedLLM(
        [
            {
                "tool_calls": [
                    {"name": "test__add", "input": {"a": 19, "b": 23}},
                    {"name": "test__shout", "input": {"text": "mcp works"}},
                    {"name": "test__fail", "input": {"reason": "expected failure"}},
                ]
            },
            {"text": "Results: {last_observation}"},
        ]
    )
    result = Agent(llm, registry, AgentConfig(plan=False)).run("use the MCP tools")

    observations = [e for e in result.events if e["type"] == "observation"]
    assert [o["output"] for o in observations[:2]] == ["42", "MCP WORKS"]
    assert observations[2]["is_error"] is True
    assert result.tool_errors == 1
    start = result.events[0]
    assert start["tool_sources"]["test__add"] == "mcp:test"
    assert start["tool_sources"]["calculator"] == "builtin"


def test_schema_validation_happens_before_the_server_call(mcp_client, registry):
    registry.extend(mcp_client.tools())
    result = registry.execute("test__add", {"a": "two", "b": 2})
    assert result.is_error and "Invalid input" in result.output


def test_cli_lists_mcp_tools(tmp_path, capsys):
    code = main(
        [
            "tools",
            "--workspace",
            str(tmp_path / "ws"),
            "--no-web",
            "--mcp",
            f"t={shlex.quote(sys.executable)} {shlex.quote(str(SERVER))}",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "t__add  [mcp:t]" in out and "calculator  [builtin]" in out


def test_config_parsing(tmp_path):
    cfg = MCPServerConfig.parse("github=npx -y @modelcontextprotocol/server-github --flag 'a b'")
    assert cfg.name == "github" and cfg.command == "npx"
    assert cfg.args == ["-y", "@modelcontextprotocol/server-github", "--flag", "a b"]
    with pytest.raises(ValueError):
        MCPServerConfig.parse("no-equals-sign")

    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"mcpServers": {"x": {"command": "uv", "args": ["run", "s.py"], "env": {"K": "V"}}}}))
    (loaded,) = load_mcp_config(path)
    assert (loaded.name, loaded.command, loaded.args, loaded.env) == ("x", "uv", ["run", "s.py"], {"K": "V"})


def test_tool_names_are_sanitized():
    assert tool_name_for("my server", "do.thing") == "my_server__do_thing"
    assert len(tool_name_for("s" * 50, "t" * 50)) == 64


def test_connection_failure_raises(tmp_path):
    config = MCPServerConfig(name="broken", command=sys.executable, args=["-c", "import sys; sys.exit(3)"])
    with (tmp_path / "err.log").open("w") as errlog, pytest.raises(MCPConnectionError, match="broken"):
        MCPClient(config, timeout=10, errlog=errlog).start()
