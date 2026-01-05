from typing import Dict
from src.application.graph_builder import AssistantGraphBuilder
from src.interfaces.cli import run


def main(text: str) -> None:
    builder = AssistantGraphBuilder()
    app = builder.build_default()
    visible: Dict[str, bool] = {
        "intent": False,
        "retrieval": False,
        "tool": False,
        "llm": True,
    }
    run(app, {"input": text}, visible)


if __name__ == "__main__":
    main("请进行工具调用并查询相关信息")
