"""Session conversation memory interface and in-memory implementation."""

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
    def get_history(self, session_id: str) -> list[ConversationTurn]:
        """Return recent turns for session_id in chronological order."""

    @abstractmethod
    def append(self, session_id: str, role: Literal["user", "assistant"], content: str) -> None:
        """Append a turn to session_id."""

    @abstractmethod
    def clear(self, session_id: str) -> None:
        """Delete stored history for session_id."""


class InMemorySessionStore(SessionMemory):
    """Thread-safe in-memory conversation store keeping the last N user+assistant turns."""

    def __init__(self, max_turns: int = 6) -> None:
        # Each turn is a (user, assistant) pair -> 2 messages per turn.
        self._max_messages = max(2, max_turns * 2)
        self._sessions: dict[str, deque[ConversationTurn]] = defaultdict(
            lambda: deque(maxlen=self._max_messages)
        )
        self._lock = threading.Lock()

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def append(self, session_id: str, role: Literal["user", "assistant"], content: str) -> None:
        with self._lock:
            self._sessions[session_id].append(ConversationTurn(role=role, content=content))

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
