"""The simulation tools as an MCP server, so that any MCP program (Claude Desktop, an editor, another agent) can use them.

Start: sim-agent-mcp      (the program that uses the server starts it itself and talks to it over stdin and stdout)
"""
from __future__ import annotations

import functools

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .tools import SIMULATION_TOOLS

server = MCPServer("sim-agent")


def _with_readable_errors(tool):
    @functools.wraps(tool)
    def wrapped(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except Exception as e:  # noqa: BLE001  (without this, MCP hides the reason from the model)
            raise ToolError(str(e) or type(e).__name__) from e
    return wrapped


for _tool in SIMULATION_TOOLS:
    server.tool()(_with_readable_errors(_tool))


def main() -> None:
    server.run()  # stdio


if __name__ == "__main__":
    main()
