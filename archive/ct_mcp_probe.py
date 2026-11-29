"""Quick check: list Context7 tools via AI Gateway Tools with the PAT and call one."""
import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mcp"], check=True)

from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client  # noqa: E402

URL = ("https://sfsenorthamerica-hol-mattmarzillo.snowflakecomputing.com/api/v2/aigateways/snowflake"
       "/v1/mcp/gateway/v2/profile/default/context7/mcp")
token = Path(".ct_pat").read_text().strip()


def field(obj, *names):
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


async def main():
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    async with streamable_http_client(URL, http_client=http) as streams:
        async with ClientSession(streams[0], streams[1]) as mcp:
            await mcp.initialize()
            tools = (await mcp.list_tools()).tools
            for t in tools:
                schema = field(t, "input_schema", "inputSchema") or {}
                print("tool:", t.name, "| args:", list(schema.get("properties", {})),
                      "| required:", schema.get("required"))
            first = tools[0]
            schema = field(first, "input_schema", "inputSchema") or {}
            args = {k: "pandas" for k in schema.get("required", []) or list(schema.get("properties", {}))[:1]}
            res = await mcp.call_tool(first.name, args)
            print("call", first.name, args, "error=", field(res, "is_error", "isError"))
            print("\n".join(getattr(c, "text", "") for c in res.content)[:800])


with ThreadPoolExecutor(1) as ex:
    ex.submit(asyncio.run, main()).result()
