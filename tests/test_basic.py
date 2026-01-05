from src.application.graph_builder import AssistantGraphBuilder
from src.application.stream_orchestrator import StreamOrchestrator


def test_graph_build():
    builder = AssistantGraphBuilder()
    app = builder.build_default()
    assert app is not None


def test_orchestrator_render():
    o = StreamOrchestrator()
    e = o.normalize_event("intent", "start", False, {})
    s = o.render(e)
    assert "意图识别" in s
