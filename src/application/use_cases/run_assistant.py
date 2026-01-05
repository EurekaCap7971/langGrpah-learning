from typing import Dict, Any, Iterable


def run_assistant(app: Any, inputs: Dict[str, Any], visible: Dict[str, bool]) -> Iterable[Dict[str, Any]]:
    if not app:
        return []
    cfg = {"configurable": {"visibility": visible}}
    for ev in app.stream_events(inputs, cfg):
        yield ev
