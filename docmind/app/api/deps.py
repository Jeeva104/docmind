"""FastAPI dependency providers reading from application state."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import Request

if TYPE_CHECKING:
    from app.core.config import Settings
    from app.core.rate_limit import InMemoryRateLimiter
    from app.services.agent import AgentService
    from app.services.embeddings import EmbeddingProvider
    from app.services.ingestion import IngestionService
    from app.services.llm import LLMProvider
    from app.services.memory import SessionMemory
    from app.services.rag import RAGService
    from app.services.tools.registry import ToolRegistry
    from app.services.vectorstore import VectorStore


@dataclass
class ServiceContainer:
    """Holds initialized service singletons for the application lifespan."""

    settings: "Settings"
    embedding_provider: "EmbeddingProvider"
    vector_store: "VectorStore"
    llm_provider: "LLMProvider"
    memory: "SessionMemory"
    ingestion_service: "IngestionService"
    rag_service: "RAGService"
    tool_registry: "ToolRegistry"
    agent_service: "AgentService"
    rate_limiter: "InMemoryRateLimiter"


def get_services(request: Request) -> ServiceContainer:
    """Retrieve the active ServiceContainer from FastAPI app state."""
    return request.app.state.services
