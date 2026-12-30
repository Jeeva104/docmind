"""Schemas for tenant-scoped audit logging."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.auth import Role

AuditEventType = Literal[
    "rag_chat",
    "rag_stream",
    "agent_chat",
    "document_upload",
    "document_delete",
    "auth_login",
    "auth_logout",
    "auth_denied",
]


class AuditEntry(BaseModel):
    """Single immutable audit event recorded for compliance and inspection."""

    event_id: str
    timestamp: datetime
    event_type: AuditEventType
    username: str
    tenant_id: str
    role: Role | str
    query: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    status: Literal["success", "denied", "error"] = "success"
    request_id: str = "-"


class AuditLogResponse(BaseModel):
    """Response returned from GET /audit/logs."""

    tenant_id: str
    entries: list[AuditEntry] = Field(default_factory=list)
    total: int = 0
