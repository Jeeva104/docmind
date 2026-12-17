"""Schemas for RAG chat and streaming."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for POST /chat and POST /chat/stream."""

    question: str = Field(..., min_length=1, max_length=4000, description="User question.")
    doc_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval.",
    )
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve.")
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Conversation session ID for multi-turn memory.",
    )


class SourceCitation(BaseModel):
    """A single cited source chunk."""

    doc_id: str | None = None
    filename: str
    page: int | None = None
    snippet: str
    score: float


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    session_id: str
