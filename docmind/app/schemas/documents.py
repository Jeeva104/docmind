"""Schemas for document ingestion, listing, and deletion."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.auth import Role


class DocumentInfo(BaseModel):
    """Metadata describing an ingested document."""

    doc_id: str
    filename: str
    content_hash: str
    file_size_bytes: int
    chunk_count: int
    page_count: int
    uploaded_at: datetime
    tenant_id: str = ""
    allowed_roles: list[Role] = Field(default_factory=list)
    uploaded_by: str = ""


class UploadItemResult(BaseModel):
    """Outcome for a single uploaded file."""

    doc_id: str
    filename: str
    chunk_count: int
    status: Literal["ingested", "duplicate"]
    tenant_id: str = ""
    allowed_roles: list[Role] = Field(default_factory=list)
    message: str = ""


class UploadResponse(BaseModel):
    """Response from POST /documents/upload."""

    documents: list[UploadItemResult] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Response from GET /documents."""

    documents: list[DocumentInfo] = Field(default_factory=list)
    total: int = 0


class DeleteDocumentResponse(BaseModel):
    """Response from DELETE /documents/{doc_id}."""

    doc_id: str
    deleted: bool = True
    chunks_removed: int = 0
