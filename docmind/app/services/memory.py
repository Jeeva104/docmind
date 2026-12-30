"""Session conversation memory interface and tenant+user-scoped in-memory implementation."""

from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass
import threading
from typing import Literal


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """Single message in a conversation session."""

    role: Literal["user", "assistant"]
    content: str


class SessionMemory(ABC):
    """Abstract interface for multi-turn conversation history storage."""

    @abstractmethod
    def get_history(
        self,
        session_id: str,
        *,
        tenant_id: str,
        username: str,
    ) -> list[ConversationTurn]:
        """Return recent turns for (tenant_id, username, session_id) in chronological order."""

    @abstractmethod
    def append(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
        *,
        tenant_id: str,
        username: str,
    ) -> None:
        """Append a turn to the tenant+user-scoped session."""

    @abstractmethod
    def clear(
        self,
        session_id: str,
        *,
        tenant_id: str,
        username: str,
    ) -> None:
        """Delete stored history for the tenant+user-scoped session."""


class InMemorySessionStore(SessionMemory):
    """Thread-safe in-memory conversation store isolated per (tenant_id, username, session_id)."""

    def __init__(self, max_turns: int = 6) -> None:
        self._max_messages = max(2, max_turns * 2)
        self._sessions: dict[tuple[str, str, str], deque[ConversationTurn]] = defaultdict(
            lambda: deque(maxlen=self._max_messages)
        )
        self._lock = threading.Lock()

    @staticmethod
    def _key(tenant_id: str, username: str, session_id: str) -> tuple[str, str, str]:
        if not tenant_id or not username or not session_id:
            raise ValueError("tenant_id, username, and session_id are required for memory access.")
        return (tenant_id, username, session_id)

    def get_history(
        self,
        session_id: str,
        *,
        tenant_id: str,
        username: str,
    ) -> list[ConversationTurn]:
        key = self._key(tenant_id, username, session_id)
        with self._lock:
            return list(self._sessions.get(key, ()))

    def append(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
        *,
        tenant_id: str,
        username: str,
    ) -> None:
        key = self._key(tenant_id, username, session_id)
        with self._lock:
            self._sessions[key].append(ConversationTurn(role=role, content=content))

    def clear(
        self,
        session_id: str,
        *,
        tenant_id: str,
        username: str,
    ) -> None:
        key = self._key(tenant_id, username, session_id)
        with self._lock:
            self._sessions.pop(key, None)
