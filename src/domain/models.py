from dataclasses import dataclass
from typing import List, Optional, Dict, Any


@dataclass
class Session:
    id: str
    user_id: str
    created_at: float
    updated_at: float


@dataclass
class Message:
    id: str
    session_id: str
    role: str
    content: str
    created_at: float


@dataclass
class NodeRun:
    id: str
    session_id: str
    node_id: str
    phase: str
    visible: bool
    payload: Optional[Dict[str, Any]]
    created_at: float


@dataclass
class ToolCall:
    id: str
    session_id: str
    tool_name: str
    status: str
    input: Dict[str, Any]
    output: Optional[Dict[str, Any]]
    created_at: float


@dataclass
class KnowledgeDoc:
    id: str
    title: str
    content: str
    source: str
    created_at: float
