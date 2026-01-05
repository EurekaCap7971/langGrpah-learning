from typing import Dict, Any, Iterable


class StreamOrchestrator:
    def __init__(self) -> None:
        self.labels = {
            "intent": "正在进行意图识别",
            "tool": "正在调用工具",
            "retrieval": "正在检索知识库",
            "llm": "正在生成回复",
        }

    def normalize_event(self, node_id: str, phase: str, visible: bool, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "node_id": node_id,
            "phase": phase,
            "visible": visible,
            "payload": payload,
        }

    def render(self, event: Dict[str, Any]) -> str:
        node = event.get("node_id")
        phase = event.get("phase")
        visible = event.get("visible")
        name = self.labels.get(node, node)
        if not visible:
            return f"[{name}] {phase}"
        payload = event.get("payload") or {}
        text = payload.get("text") or ""
        return f"[{name}] {phase} {text}"

    def to_lines(self, events: Iterable[Dict[str, Any]]) -> Iterable[str]:
        for e in events:
            yield self.render(e)
