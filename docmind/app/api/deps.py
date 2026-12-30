"""FastAPI dependency providers reading from application state and verifying JWT auth."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.exceptions import ForbiddenError, UnauthorizedError
from app.schemas.auth import AuthenticatedUser, Role

if TYPE_CHECKING:
    from app.core.config import Settings
    from app.core.rate_limit import InMemoryRateLimiter
    from app.services.agent import AgentService
    from app.services.audit import AuditService
    from app.services.auth import AuthService
    from app.services.embeddings import EmbeddingProvider
    from app.services.ingestion import IngestionService
    from app.services.llm import LLMProvider
    from app.services.memory import SessionMemory
    from app.services.rag import RAGService
    from app.services.tools.registry import ToolRegistry
    from app.services.vectorstore import VectorStore

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class ServiceContainer:
    """Holds initialized service singletons for the application lifespan."""

    settings: "Settings"
    embedding_provider: "EmbeddingProvider"
    vector_store: "VectorStore"
    llm_provider: "LLMProvider"
    memory: "SessionMemory"
    auth_service: "AuthService"
    audit_service: "AuditService"
    ingestion_service: "IngestionService"
    rag_service: "RAGService"
    tool_registry: "ToolRegistry"
    agent_service: "AgentService"
    rate_limiter: "InMemoryRateLimiter"


def get_services(request: Request) -> ServiceContainer:
    """Retrieve the active ServiceContainer from FastAPI app state."""
    return request.app.state.services


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    services: ServiceContainer = Depends(get_services),
) -> AuthenticatedUser:
    """Extract and validate Bearer JWT, returning the verified user identity."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError("Missing or invalid Authorization header.")
    return services.auth_service.verify_token(credentials.credentials)


def require_roles(*allowed_roles: Role):
    """Dependency factory enforcing RBAC against the verified JWT role claim."""

    def _checker(
        request: Request,
        user: AuthenticatedUser = Depends(get_current_user),
        services: ServiceContainer = Depends(get_services),
    ) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            services.audit_service.record(
                event_type="auth_denied",
                username=user.username,
                tenant_id=user.tenant_id,
                role=user.role,
                query=f"{request.method} {request.url.path}",
                status="denied",
            )
            raise ForbiddenError(
                f"Role '{user.role}' is not permitted to perform this action."
            )
        return user

    return _checker
