"""Common API schemas (errors, health)."""

from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Consistent structured error response returned by all error handlers."""

    error: str = Field(..., description="Machine-readable error code.")
    message: str = Field(..., description="Human-readable error description.")
    request_id: str = Field(..., description="Correlation request ID.")
    details: dict[str, Any] | None = Field(default=None, description="Optional structured metadata.")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    app: str
    version: str
    environment: str
    llm_model: str
    embedding_model: str
    documents_indexed: int = 0
