"""A small MCP server used to demo the stdio adapter.

uv run ai-agent tools --mcp "demo=uv run python examples/demo_mcp_server.py"
"""

from datetime import UTC, datetime

from mcp.server.mcpserver import MCPServer

server = MCPServer("demo")


@server.tool()
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


@server.tool()
def utc_now() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


@server.tool()
def reverse(text: str) -> str:
    """Reverse a string."""
    return text[::-1]


if __name__ == "__main__":
    server.run()
