"""MCP server (stdio) that exposes the harness tools to Claude Code or any MCP client.

By default it forwards to a running harness server (``llm2real serve`` on the robot PC,
reached at --url / $LLM2REAL_URL). With --sim it runs a simulated harness in-process.

Register with Claude Code (from the project folder):
  claude mcp add llm2real -- .venv/bin/llm2real mcp --url http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import asyncio
import base64

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from llm2real import PROJECT_ROOT
from llm2real.client import DEFAULT_URL, RemoteExecutor
from llm2real.tools import TOOLS, Executor


def instructions() -> str:
    path = PROJECT_ROOT / "prompts" / "system.md"
    return path.read_text() if path.exists() else ""


def build_server(executor: Executor) -> Server:
    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=t["name"], description=t["description"], input_schema=t["input_schema"])
            for t in TOOLS
        ])

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        result = await anyio.to_thread.run_sync(executor.call, params.name, dict(params.arguments or {}))
        content: list = [types.TextContent(type="text", text=result.text)]
        for name, data in result.images:
            content.append(types.TextContent(type="text", text=f"[camera: {name}]"))
            content.append(types.ImageContent(type="image", data=base64.b64encode(data).decode(),
                                              mime_type="image/jpeg"))
        return types.CallToolResult(content=content, is_error=result.is_error)

    return Server("llm2real", instructions=instructions(), on_list_tools=list_tools, on_call_tool=call_tool)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="MCP server for the llm2real harness")
    ap.add_argument("--url", default=DEFAULT_URL, help="harness server URL (default $LLM2REAL_URL or localhost:8765)")
    ap.add_argument("--sim", action="store_true", help="run a simulated harness in-process instead")
    args = ap.parse_args(argv)

    if args.sim:
        from llm2real.config import load_config
        from llm2real.server import build_harness
        from llm2real.tools import LocalExecutor

        harness = build_harness(load_config(robot={"backend": "sim"}))
        harness.connect()
        executor: Executor = LocalExecutor(harness)
    else:
        executor = RemoteExecutor(args.url)

    server = build_server(executor)

    async def run() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(run())


if __name__ == "__main__":
    main()
