"""An example MCP server exposing a couple of small tools over stdio.

Model Context Protocol (MCP) is a standard way to expose tools to any agent.
Write the tool once here, and any MCP-aware client can call it. The research
agent picks these up when MCP_SERVERS in .env points at this file
(see src/mcp_tools.py).

Run it on its own to check it starts:
    uv run python tools_server.py        # waits on stdin; Ctrl-C to stop
    uv run mcp dev tools_server.py       # opens the MCP Inspector (needs mcp[cli])
"""
from datetime import date

from mcp.server import MCPServer

mcp = MCPServer("scout-tools")


@mcp.tool()
def word_count(text: str) -> int:
    """Count the number of words in a piece of text."""
    return len(text.split())


@mcp.tool()
def today() -> str:
    """Return today's date as YYYY-MM-DD (the server's local date)."""
    return date.today().isoformat()


if __name__ == "__main__":
    mcp.run()  # no argument => stdio transport
