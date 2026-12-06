from __future__ import annotations

import math

import httpx
import pytest

from ai_agent.tools import Tool, ToolError, ToolRegistry, Workspace
from ai_agent.tools.calculator import evaluate
from ai_agent.tools.web import html_to_text, web_fetch_tool


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 ** 10", 1024),
        ("-4 + 10 // 3", -1),
        ("sqrt(16) + abs(-2)", 6.0),
        ("round(pi, 2)", 3.14),
        ("max(1, 5, 3)", 5),
    ],
)
def test_calculator_evaluates(expr, expected):
    assert evaluate(expr) == expected


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("__import__('os')", "unknown function"),
        ("1 / 0", "division by zero"),
        ("2 ** 100000", "exponent"),
        ("x + 1", "unknown name"),
        ("1 +", "could not parse"),
        ("'a' * 3", "unsupported syntax"),
        ("sqrt(-1)", "sqrt"),
    ],
)
def test_calculator_rejects(expr, message):
    with pytest.raises(ToolError, match=message):
        evaluate(expr)


def test_calculator_tool_formats_floats(registry):
    assert registry.execute("calculator", {"expression": "10 / 4"}).output == "2.5"
    assert registry.execute("calculator", {"expression": "10 / 2"}).output == "5"
    assert float(registry.execute("calculator", {"expression": "pi"}).output) == pytest.approx(math.pi)


def test_file_tools_round_trip(registry, workspace):
    out = registry.execute("write_file", {"path": "notes/a.txt", "content": "hello"})
    assert not out.is_error
    assert (workspace / "notes" / "a.txt").read_text() == "hello"
    registry.execute("write_file", {"path": "notes/a.txt", "content": " world", "append": True})
    assert registry.execute("read_file", {"path": "notes/a.txt"}).output == "hello world"
    listing = registry.execute("list_files", {"recursive": True}).output
    assert "notes/" in listing and "notes/a.txt" in listing


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "notes/../../x", ""])
def test_workspace_blocks_escapes(registry, path):
    result = registry.execute("read_file", {"path": path})
    assert result.is_error


def test_workspace_blocks_symlink_escape(tmp_path):
    ws = Workspace(tmp_path / "ws")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (ws.root / "link.txt").symlink_to(outside)
    with pytest.raises(ToolError, match="escapes"):
        ws.resolve("link.txt")


def test_read_missing_file(registry):
    result = registry.execute("read_file", {"path": "nope.txt"})
    assert result.is_error and "not found" in result.output


def test_registry_rejects_duplicates_and_bad_names():
    reg = ToolRegistry()
    tool = Tool("echo", "echo", {"type": "object"}, lambda a: "x")
    reg.register(tool)
    with pytest.raises(ValueError):
        reg.register(tool)
    with pytest.raises(ValueError):
        Tool("has space", "bad", {"type": "object"}, lambda a: "x")


def test_registry_truncates_long_observations():
    reg = ToolRegistry(max_observation_chars=10)
    reg.register(Tool("big", "big", {"type": "object"}, lambda a: "x" * 50))
    out = reg.execute("big", {}).output
    assert out.startswith("x" * 10) and "truncated 40 characters" in out


def test_registry_rejects_non_dict_input(registry):
    result = registry.execute("calculator", "1 + 1")
    assert result.is_error and "JSON object" in result.output


# -- web_fetch -------------------------------------------------------------


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_web_fetch_allowlisted_html_is_converted_to_text():
    def handler(request):
        assert request.url.host == "docs.example.com"
        body = (
            "<html><head><style>p{}</style><script>evil()</script></head>"
            "<body><h1>Title</h1><p>Hello &amp; welcome</p></body></html>"
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/html"})

    tool = web_fetch_tool(["example.com"], client=_client(handler))
    out = tool.handler({"url": "https://docs.example.com/page"})
    assert "Title" in out and "Hello & welcome" in out
    assert "evil" not in out and "<p>" not in out


def test_web_fetch_blocks_domains_outside_allowlist():
    tool = web_fetch_tool(["example.com"], client=_client(lambda r: httpx.Response(200)))
    with pytest.raises(ToolError, match="not in the allowlist"):
        tool.handler({"url": "https://evil-example.com/"})
    with pytest.raises(ToolError, match="http and https"):
        tool.handler({"url": "file:///etc/passwd"})


def test_web_fetch_checks_redirect_targets():
    def handler(request):
        return httpx.Response(302, headers={"location": "https://attacker.net/steal"})

    tool = web_fetch_tool(["example.com"], client=_client(handler))
    with pytest.raises(ToolError, match="attacker.net"):
        tool.handler({"url": "https://example.com/redirect"})


def test_web_fetch_http_error():
    tool = web_fetch_tool(["example.com"], client=_client(lambda r: httpx.Response(404, text="missing")))
    with pytest.raises(ToolError, match="HTTP 404"):
        tool.handler({"url": "https://example.com/missing"})


def test_html_to_text_collapses_whitespace():
    assert html_to_text("<p>a</p>\n\n\n<p>b   c</p>") == "a\n\nb c"
