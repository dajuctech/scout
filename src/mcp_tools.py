"""Load tools from an MCP server and expose them as LangChain tools.

Model Context Protocol (MCP) lets you write a tool once (see tools_server.py) and
call it from any MCP-aware agent. The course did this with langchain-mcp-adapters;
that package is archived and no longer imports against mcp 2.x, so Scout talks to
the server with the maintained `mcp` client directly and wraps each remote tool.

Each call opens a fresh stdio session to the server, runs the one tool, and closes
it — stateless and simple, at the cost of a subprocess per call. Fine for a few
research steps; a long-lived session would be the next step for heavier use.
"""
import asyncio
import sys
from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import create_model

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    HAVE_MCP = True
except Exception:  # the optional `mcp` extra isn't installed
    HAVE_MCP = False

# JSON-schema type -> Python type, for building each tool's argument model.
_PY = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}


def _params(server_path):
    return StdioServerParameters(command=sys.executable, args=[server_path])


async def _discover(server_path):
    async with stdio_client(_params(server_path)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return (await session.list_tools()).tools


async def _call_remote(server_path, name, arguments):
    async with stdio_client(_params(server_path)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(name, arguments)
            return "\n".join(getattr(c, "text", "") for c in res.content)


def _run(coro):
    """Run an async coroutine from sync agent code."""
    try:
        return asyncio.run(coro)
    except RuntimeError:  # an event loop is already running — run in a worker thread
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            return ex.submit(lambda: asyncio.run(coro)).result()


def _args_model(name, schema):
    """Turn an MCP tool's JSON input schema into a Pydantic args model."""
    props = (schema or {}).get("properties", {})
    required = set((schema or {}).get("required", []))
    fields = {}
    for field, spec in props.items():
        typ = _PY.get(spec.get("type"), str)
        fields[field] = (typ, ...) if field in required else (Optional[typ], None)
    return create_model(f"{name}_Args", **fields)


def load_mcp_tools(server_path):
    """Return one LangChain StructuredTool per tool the server exposes, or [] if MCP
    isn't installed or the server can't be reached (the agent still has its own tools)."""
    if not HAVE_MCP:
        return []
    try:
        specs = _run(_discover(server_path))
    except Exception as e:
        print(f"MCP: could not load tools from {server_path}: {e}")
        return []
    tools = []
    for spec in specs:
        def make(tool_name):
            def _fn(**kwargs):
                return _run(_call_remote(server_path, tool_name, kwargs))
            return _fn

        tools.append(StructuredTool(
            name=spec.name,
            description=spec.description or spec.name,
            args_schema=_args_model(spec.name, spec.input_schema),
            func=make(spec.name),
        ))
    return tools


def load_all(server_paths):
    """Load tools from several MCP server scripts (config.MCP_SERVERS)."""
    tools = []
    for path in server_paths:
        tools.extend(load_mcp_tools(path))
    return tools


if __name__ == "__main__":
    for t in load_all(sys.argv[1:] or ["tools_server.py"]):
        print("loaded MCP tool:", t.name, "-", t.description)
