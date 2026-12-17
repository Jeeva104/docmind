"""Chat endpoints: RAG (/chat, /chat/stream) and tool-calling agent (/agent/chat)."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import ServiceContainer, get_services
from app.core.rate_limit import get_client_ip
from app.schemas.agent import AgentChatRequest, AgentChatResponse
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


def _enforce_rate_limit(
    request: Request,
    services: ServiceContainer = Depends(get_services),
) -> None:
    services.rate_limiter.check(get_client_ip(request))


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question grounded in uploaded documents (RAG)",
    dependencies=[Depends(_enforce_rate_limit)],
)
async def rag_chat(
    payload: ChatRequest,
    services: ServiceContainer = Depends(get_services),
) -> ChatResponse:
    """Run conversational RAG and return a grounded answer with citations."""
    return await services.rag_service.answer(
        question=payload.question,
        doc_ids=payload.doc_ids,
        top_k=payload.top_k,
        session_id=payload.session_id,
    )


@router.post(
    "/chat/stream",
    summary="Stream a RAG answer via Server-Sent Events (SSE)",
    dependencies=[Depends(_enforce_rate_limit)],
)
async def rag_chat_stream(
    payload: ChatRequest,
    services: ServiceContainer = Depends(get_services),
) -> StreamingResponse:
    """Stream citations and generated answer tokens as text/event-stream."""
    generator = services.rag_service.stream_answer(
        question=payload.question,
        doc_ids=payload.doc_ids,
        top_k=payload.top_k,
        session_id=payload.session_id,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/agent/chat",
    response_model=AgentChatResponse,
    summary="Run the multi-step tool-calling agent",
    dependencies=[Depends(_enforce_rate_limit)],
)
async def agent_chat(
    payload: AgentChatRequest,
    services: ServiceContainer = Depends(get_services),
) -> AgentChatResponse:
    """Execute the LLM agent loop with document search, summarizer, calculator, and datetime tools."""
    return await services.agent_service.run(
        message=payload.message,
        session_id=payload.session_id,
    )
