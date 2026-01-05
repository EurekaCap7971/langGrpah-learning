import asyncio
import anyio
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

# 直接导入 FastMCP 实例
from pre_build_practice.mcp_server import mcp

async def main():
    print("正在创建内存中的 MCP 连接通道...")
    
    # 1. 创建成对的内存流 (Memory Streams)
    # 这模拟了网络连接或标准输入输出：一端的写入会成为另一端的读取
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        
        # 2. 使用 TaskGroup 管理并发任务
        # 我们需要同时运行服务器的消息处理循环和客户端的业务逻辑
        async with anyio.create_task_group() as tg:
            
            # 启动服务器端逻辑
            print("正在启动内存服务器...")
            # mcp._mcp_server 是底层的 LowLevelServer，它负责处理 MCP 协议消息
            tg.start_soon(lambda: mcp._mcp_server.run(
                server_read, 
                server_write, 
                mcp._mcp_server.create_initialization_options()
            ))
            
            # 启动客户端逻辑
            print("正在初始化客户端会话...")
            # ClientSession 只需要输入流和输出流，它并不关心流的另一端是远程服务器还是本地内存对象
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()
                
                # 现在可以像平常一样使用 session 了
                print("连接成功！正在获取工具列表...")
                tools = await session.list_tools()
                print(f"发现 {len(tools.tools)} 个工具")
                for tool in tools.tools:
                    print(f"- {tool.name}: {tool.description}")
                
                # 调用工具
                print("\n正在调用 search_weather 工具...")
                result = await session.call_tool(
                    "search_weather", 
                    arguments={"location": "上海"}
                )
                print(f"调用结果: {result.content}")
            
            # 客户端会话结束后，我们需要取消服务器任务，否则它会一直等待新消息
            print("\n客户端会话结束，关闭服务器...")
            tg.cancel_scope.cancel()

if __name__ == "__main__":
    asyncio.run(main())
