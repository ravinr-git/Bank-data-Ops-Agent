"""MCP server: offers the agent's database tools to any MCP app."""

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from app.tools import ALL_TOOLS

# Create the server and give it a name
mcp = MCPServer("bank-data-ops", version="0.1.0")

# Take each of your six tools and offer it through MCP
for t in ALL_TOOLS:
    mcp.add_tool(
        t.func,
        name=t.name,
        annotations=ToolAnnotations(read_only_hint=True),
    )

# Start the server when this file is run
if __name__ == "__main__":
    mcp.run()
