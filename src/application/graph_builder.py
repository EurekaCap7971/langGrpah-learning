from typing import Any, Dict, List, TypedDict
from langgraph.graph import StateGraph


class AssistantGraphBuilder:
    def __init__(self) -> None:
        class DefaultState(TypedDict, total=False):
            input: str
            route: str
            retrieval: List[str]
            tool_result: Dict[str, Any]
            output: str

        self.graph = StateGraph(DefaultState)

    def add_nodes(self, nodes: Dict[str, Any]) -> None:
        if not nodes:
            return
        for name, node in nodes.items():
            self.graph.add_node(name, node)

    def add_edges(self, edges: Dict[str, str]) -> None:
        if not edges:
            return
        for src, dst in edges.items():
            self.graph.add_edge(src, dst)

    def compile(self) -> Any:
        return self.graph.compile()

    def build_default(self) -> Any:
        self.graph.add_node("intent", self._intent_node)
        self.graph.add_node("retrieval", self._retrieval_node)
        self.graph.add_node("tool", self._tool_node)
        self.graph.add_node("llm", self._llm_node)
        self.graph.add_conditional_edges("intent", self._router, {
            "retrieval": "retrieval",
            "tool": "tool",
            "chat": "llm",
        })
        self.graph.add_edge("retrieval", "llm")
        self.graph.add_edge("tool", "llm")
        self.graph.set_entry_point("intent")
        self.graph.set_finish_point("llm")
        return self.graph.compile()

    @staticmethod
    def _intent_node(state: Dict[str, Any]) -> Dict[str, Any]:
        text = state.get("input") or ""
        if not text:
            return {"route": "chat"}
        if "查询" in text:
            return {"route": "retrieval"}
        if "工具" in text:
            return {"route": "tool"}
        return {"route": "chat"}

    @staticmethod
    def _retrieval_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return {"retrieval": ["片段A", "片段B"]}

    @staticmethod
    def _tool_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return {"tool_result": {"ok": True}}

    @staticmethod
    def _llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
        text = state.get("input") or ""
        docs = state.get("retrieval") or []
        tool = state.get("tool_result") or {}
        ans = text
        if docs:
            ans += " " + " ".join(docs)
        if tool:
            ans += " 工具已调用"
        return {"output": ans}

    @staticmethod
    def _router(state: Dict[str, Any]) -> str:
        return state.get("route") or "chat"
