"""Schemas for the tool-calling agent endpoint."""

from typing import Any

from pydantic import BaseModel, Field


class AgentChatRequest(BaseModel):
    """Request body for POST /agent/chat."""

    message: str = Field(..., min_length=1, max_length=4000, description="User instruction or question.")
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional session ID for conversation history.",
    )


class AgentStep(BaseModel):
    """Trace record of a single tool invocation made by the agent."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result_preview: str
    latency_ms: float
    success: bool = True


class AgentChatResponse(BaseModel):
    """Response body for POST /agent/chat."""

    answer: str
    steps: list[AgentStep] = Field(default_factory=list)
    iterations: int
    session_id: str
