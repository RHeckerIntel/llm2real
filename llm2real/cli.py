"""Command line entry point: ``llm2real <command>``."""

from __future__ import annotations

import sys

COMMANDS = {
    "analyze": ("llm2real.analyze", "analyze the teleop dataset and write assets/"),
    "serve": ("llm2real.server", "run the robot harness HTTP server (robot PC, or --sim)"),
    "mcp": ("llm2real.mcp_server", "MCP server exposing the harness tools (for Claude Code)"),
    "agent": ("llm2real.agent", "standalone Claude API agent that drives the harness"),
    "call": ("llm2real.client", "call a single harness tool from the shell"),
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: llm2real <command> [options]\n\ncommands:")
        for name, (_, desc) in COMMANDS.items():
            print(f"  {name:8s} {desc}")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 2)
    module = __import__(COMMANDS[sys.argv[1]][0], fromlist=["main"])
    module.main(sys.argv[2:])
