from abc import ABC, abstractmethod
from typing import Optional, List
from ..models import Session, Message, NodeRun, ToolCall, KnowledgeDoc


class SessionRepository(ABC):
    @abstractmethod
    def get(self, id: str) -> Optional[Session]:
        raise NotImplementedError

    @abstractmethod
    def save(self, item: Session) -> None:
        raise NotImplementedError


class MessageRepository(ABC):
    @abstractmethod
    def list_by_session(self, session_id: str) -> List[Message]:
        raise NotImplementedError

    @abstractmethod
    def save(self, item: Message) -> None:
        raise NotImplementedError


class NodeRunRepository(ABC):
    @abstractmethod
    def save(self, item: NodeRun) -> None:
        raise NotImplementedError


class ToolCallRepository(ABC):
    @abstractmethod
    def save(self, item: ToolCall) -> None:
        raise NotImplementedError


class KnowledgeDocRepository(ABC):
    @abstractmethod
    def save(self, item: KnowledgeDoc) -> None:
        raise NotImplementedError

    @abstractmethod
    def get(self, id: str) -> Optional[KnowledgeDoc]:
        raise NotImplementedError
