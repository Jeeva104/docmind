"""Shared Pydantic schemas."""

from app.schemas.agent import AgentChatRequest, AgentChatResponse, AgentStep
from app.schemas.audit import AuditEntry, AuditLogResponse
from app.schemas.auth import (
    AuthenticatedUser,
    LoginRequest,
    LoginResponse,
    LogoutResponse,
    Role,
)
from app.schemas.chat import ChatRequest, ChatResponse, SourceCitation
from app.schemas.common import ErrorResponse, HealthResponse
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    UploadItemResult,
    UploadResponse,
)

__all__ = [
    "AgentChatRequest",
    "AgentChatResponse",
    "AgentStep",
    "AuditEntry",
    "AuditLogResponse",
    "AuthenticatedUser",
    "ChatRequest",
    "ChatResponse",
    "DeleteDocumentResponse",
    "DocumentInfo",
    "DocumentListResponse",
    "ErrorResponse",
    "HealthResponse",
    "LoginRequest",
    "LoginResponse",
    "LogoutResponse",
    "Role",
    "SourceCitation",
    "UploadItemResult",
    "UploadResponse",
]
