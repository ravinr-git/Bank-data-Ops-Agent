"""The MCP server offers the same tools, with the same safety, as the agent."""

import asyncio

from mcp import Client

from app.mcp_server import mcp
from app.tools import ALL_TOOLS


def call(name, args):
    async def go():
        async with Client(mcp) as client:
            return await client.call_tool(name, args)

    return asyncio.run(go())


def test_lists_every_tool():
    async def go():
        async with Client(mcp) as client:
            return await client.list_tools()

    names = {t.name for t in asyncio.run(go()).tools}
    assert names == {t.name for t in ALL_TOOLS}


def test_november_has_11_missing():
    result = call("reconcile_source_target",
                  {"start_date": "2026-11-01", "end_date": "2026-11-30"})
    assert result.structured_content["missing_in_target"]["count"] == 11


def test_drop_table_is_blocked():
    result = call("run_sql", {"query": "DROP TABLE customers"})
    assert "error" in result.structured_content
