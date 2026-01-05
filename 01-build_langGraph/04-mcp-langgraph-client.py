import asyncio
import json
from typing import Any, Callable, Dict, List, Optional, Type
from pydantic import BaseModel, create_model, Field
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from fastmcp import FastMCP, Client
from mcp import ClientSession
import anyio

# 导入我们的工具函数和模型
from pre_build_practice.mcp_server import mcp
from utils.tongyi_model import get_tongyi_model

class LangGraphMcpClient(Client):
    """
    继承自 fastmcp.Client 的 MCP 客户端，
    增加了将 MCP 工具转换为 LangChain 工具的功能。
    """
    def __init__(self, server: FastMCP):
        # 注意：fastmcp.Client 的构造函数支持直接传入 FastMCP 实例。
        # 它内部会调用 infer_transport 方法，将 FastMCP 实例包装为 FastMCPTransport。
        # 这种设计允许我们在同一进程内方便地进行客户端-服务端通信。
        super().__init__(transport=server)

    def _get_python_type(self, schema_type: str) -> Type:
        """简单的 JSON Schema 类型到 Python 类型映射"""
        type_map = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": List[Any],
            "object": Dict[str, Any],
            "null": type(None)
        }
        return type_map.get(schema_type, Any)

    async def get_langchain_tools(self) -> List[BaseTool]:
        """
        获取 MCP 工具并转换为 LangChain 工具格式
        必须在 async with client: 上下文中使用
        """
        # self.session 是父类提供的属性，只有在连接建立后才可用
        mcp_tools_list = await self.session.list_tools()
        langchain_tools = []

        for tool in mcp_tools_list.tools:
            # 1. 动态创建参数模型 (Pydantic model)
            fields = {}
            if tool.inputSchema and "properties" in tool.inputSchema:
                for prop_name, prop_schema in tool.inputSchema["properties"].items():
                    schema_type = prop_schema.get("type", "string")
                    python_type = self._get_python_type(schema_type)
                    
                    # 必填项判断：简单起见，如果字段在 required 列表中，或者是默认行为，我们暂且认为是必填
                    # 完善的实现应该检查 tool.inputSchema.get("required", [])
                    # 这里我们使用 Pydantic 的 Field 来定义
                    
                    description = prop_schema.get("description", "")
                    fields[prop_name] = (python_type, Field(description=description))
            
            # 创建 Pydantic 模型
            ArgsModel = create_model(f"{tool.name}Args", **fields)

            # 2. 定义异步执行函数
            # 注意：必须捕获当前循环中的 tool.name
            async def _execute(_name=tool.name, **kwargs):
                # 直接使用父类的 session 调用工具
                result = await self.session.call_tool(_name, arguments=kwargs)
                # 提取文本内容
                texts = [c.text for c in result.content if c.type == 'text']
                return "\n".join(texts)

            # 3. 创建 StructuredTool
            lc_tool = StructuredTool.from_function(
                coroutine=_execute,
                name=tool.name,
                description=tool.description or "",
                args_schema=ArgsModel
            )
            langchain_tools.append(lc_tool)

        return langchain_tools

async def main():
    print("--- 启动 LangGraphMcpClient 演示 ---")
    
    # 1. 使用上下文管理器启动客户端
    # 这里直接实例化我们的自定义 Client，并传入 mcp server 实例
    async with LangGraphMcpClient(mcp) as client:
        print("✅ MCP Client 连接成功")
        
        # 2. 获取转换后的 LangChain 工具
        tools = await client.get_langchain_tools()
        print(f"✅ 获取到 {len(tools)} 个工具:")
        for t in tools:
            print(f"  - {t.name}: {t.description}")
            print(f"    参数模型: {t.args_schema.schema_json()}")

        # 3. 初始化 LLM
        model = get_tongyi_model()
        print("✅ LLM 初始化完成")

        # 4. 创建 LangGraph Agent (ReAct 模式)
        agent = create_react_agent(model, tools)
        print("✅ LangGraph Agent 创建完成")

        # 5. 执行测试查询
        # 测试1: 简单查询 (字符串参数)
        query1 = "请帮我查一下上海的天气"
        print(f"\n🤖 用户输入 1: {query1}")
        result1 = await agent.ainvoke({"messages": [HumanMessage(content=query1)]})
        for msg in result1["messages"]:
            print(f"[{msg.type}]: {msg.content}")

        # 测试2: 复杂查询 (整数参数)
        query2 = "计算一下 123 加 456 等于多少"
        print(f"\n🤖 用户输入 2: {query2}")
        result2 = await agent.ainvoke({"messages": [HumanMessage(content=query2)]})
        for msg in result2["messages"]:
            print(f"[{msg.type}]: {msg.content}")

if __name__ == "__main__":
    asyncio.run(main())
