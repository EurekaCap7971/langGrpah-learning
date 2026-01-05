from fastmcp import FastMCP
import datetime

mcp=FastMCP("工具验证")

@mcp.tool()
async def search_weather(location: str):
    """Search weather for a location."""
    return f"Current weather in {location} is 72F"

@mcp.tool()
async def search_time(timezone: str) -> str:
    """根据时区查询当前时间"""
    now = datetime.datetime.now()
    return f"当前时间是{now}"

@mcp.tool()
def calculate_sum(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b

if __name__ == "__main__":
    mcp.run(transport="streamable-http", port=8000)