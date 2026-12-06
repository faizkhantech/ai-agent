"""Minimal stdio MCP server used by test_mcp.py."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("test-server")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool()
def shout(text: str) -> str:
    """Upper-case a string."""
    return text.upper()


@server.tool()
def fail(reason: str) -> str:
    """Always raises."""
    raise ValueError(reason)


if __name__ == "__main__":
    server.run()
