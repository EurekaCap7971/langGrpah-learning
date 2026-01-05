

from typing import Any
import os


def build_graph_png(app: Any):
    """
    生成编译后的状态图的PNG图片
    """
    png_data = app.get_graph().draw_mermaid_png()
    with open("current_agent_workflow.png", "wb") as f:
        f.write(png_data)

def setup_langsmith():
    """设置LangSmith配置"""
    try:
        # 设置环境变量 - 建议从环境变量获取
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