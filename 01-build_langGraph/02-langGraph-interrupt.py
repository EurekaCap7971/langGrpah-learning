
import asyncio
import sys
import os

# Add the parent directory to the path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import Client

from pre_build_practice.mcp_server import mcp

async def main():
    async with Client(mcp) as client:
        response = await client.call_tool(
            name="search_weather",
            arguments={"location": "北京"}
        )
        print(response)

asyncio.run(main())