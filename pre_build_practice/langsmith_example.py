"""
LangSmith监控示例 - 展示如何启用LangSmith追踪
"""

import os
from utils.config_reader import get_config_value
from tongyi_model import get_tongyi_model
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

# ==============================
# LangSmith 配置
# ==============================
def setup_langsmith():
    """设置LangSmith配置"""
    try:
        # 设置环境变量 - 建议从环境变量获取，此处仅为示例逻辑
        # 在运行前请确保 export LANGSMITH_API_KEY="..."
        api_key = os.environ.get("LANGSMITH_API_KEY")
        if not api_key:
             print("⚠️ 未检测到 LANGSMITH_API_KEY 环境变量，请先设置")
             return

        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = "langgraph-mapreduce-demo"
        os.environ["LANGSMITH_PROJECT_ENV"] = "development"
        os.environ["LANGSMITH_SAMPLE_RATE"] = "1.0"

        print("🔍 LangSmith已启用 - 项目: langgraph-mapreduce-demo")

    except Exception as e:
        print(f"⚠️ LangSmith配置失败: {e}")

# ==============================
# 工具定义
# ==============================
@tool
def search_weather(location: str):
    """Search weather for a location."""
    return f"Current weather in {location} is 72F"

@tool
def search_time(timeZone: str):
    """根据时区查询当前时间"""
    import datetime
    if timeZone =='东八区':
        return f'当前时间是{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
    return '当前时间不知道'

# ==============================
# 主程序
# ==============================
def main():
    """主函数 - 启用LangSmith监控"""

    # 1. 设置LangSmith
    setup_langsmith()

    try:
        # 2. 初始化模型
        model = get_tongyi_model()

        # 3. 创建Agent - 这个过程会被LangSmith追踪
        agent = create_react_agent(
            model=model,
            tools=[search_weather, search_time],
            prompt="你是一个智能助手，可以根据用户的提问来调用对应的工具"
        )

        # 4. 执行Agent调用 - 这个过程也会被追踪
        print("\n🤖 测试1: 查询天气")
        response1 = agent.invoke({
            "messages": [{"role": "user", "content": "上海今天天气怎么样"}]}
        )
        print(f"💬 回答: {response1['messages'][-1].content}")

        print("\n🤖 测试2: 查询时间")
        response2 = agent.invoke({
            "messages": [{"role": "user", "content": "现在几点了？"}]}
        )
        print(f"💬 回答: {response2['messages'][-1].content}")

        print("\n🤖 测试3: 组合查询")
        response3 = agent.invoke({
            "messages": [{"role": "user", "content": "查询北京天气和当前时间"}]}
        )
        print(f"💬 回答: {response3['messages'][-1].content}")

        print("\n📊 所有执行过程已记录到LangSmith，请登录LangSmith查看详细追踪信息")

    except Exception as e:
        print(f"❌ 程序执行出错: {e}")

if __name__ == "__main__":
    main()
