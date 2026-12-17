"""Schemas for document ingestion, listing, and deletion."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    """Metadata describing an ingested document."""

    doc_id: str
    filename: str
    content_hash: str
    file_size_bytes: int
    chunk_count: int
    page_count: int
    uploaded_at: datetime


class UploadItemResult(BaseModel):
    """Outcome for a single uploaded file."""

    doc_id: str
    filename: str
    chunk_count: int
    status: Literal["ingested", "duplicate"]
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
