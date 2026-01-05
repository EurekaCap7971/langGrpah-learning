from typing import Dict, Any, Iterable


def sse_events(app: Any, inputs: Dict[str, Any], visible: Dict[str, bool]) -> Iterable[str]:
    for ev in app.stream_events(inputs, {"configurable": {"visibility": visible}}):
        if not isinstance(ev, dict):
            continue
        node = ev.get("node") or "node"
        phase = ev.get("phase") or "progress"
        vis = visible.get(node, True)
        payload = ev.get("payload") or {}
        data = {"node_id": node, "phase": phase, "visible": vis, "payload": payload}
        yield f"data: {data}\n\n"
