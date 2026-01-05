import sys
import asyncio
from typing import Dict, Any
from ..application.stream_orchestrator import StreamOrchestrator


def run(app: Any, inputs: Dict[str, Any], visible: Dict[str, bool]) -> None:
    orch = StreamOrchestrator()

    async def _stream():
        async for ev in app.astream_events(inputs, {"configurable": {"visibility": visible}}):
            if not isinstance(ev, dict):
                continue
            node = ev.get("node") or "node"
            phase = ev.get("phase") or "progress"
            vis = visible.get(node, True)
            payload = ev.get("payload") or {}
            line = orch.render(orch.normalize_event(node, phase, vis, payload))
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    asyncio.run(_stream())
