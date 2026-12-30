"""Chat endpoints: RAG (/chat, /chat/stream) and tool-calling agent (/agent/chat) with JWT isolation."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import ServiceContainer, get_current_user, get_services
from app.core.rate_limit import get_client_ip
from app.schemas.agent import AgentChatRequest, AgentChatResponse
from app.schemas.auth import AuthenticatedUser
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


def _enforce_rate_limit(
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    services: ServiceContainer = Depends(get_services),
) -> None:
    rate_key = f"{user.tenant_id}:{user.username}:{get_client_ip(request)}"
    services.rate_limiter.check(rate_key)


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question grounded in tenant- and role-accessible documents (RAG)",
    dependencies=[Depends(_enforce_rate_limit)],
)
async def rag_chat(
    payload: ChatRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    services: ServiceContainer = Depends(get_services),
) -> ChatResponse:
    """Run conversational RAG strictly scoped to the verified JWT's tenant_id and role."""
    return await services.rag_service.answer(
        question=payload.question,
        user=user,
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
    user: AuthenticatedUser = Depends(get_current_user),
    services: ServiceContainer = Depends(get_services),
) -> StreamingResponse:
    """Stream citations and generated answer tokens scoped strictly to the verified JWT."""
    generator = services.rag_service.stream_answer(
        question=payload.question,
        user=user,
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
    user: AuthenticatedUser = Depends(get_current_user),
    services: ServiceContainer = Depends(get_services),
) -> AgentChatResponse:
    """Execute the LLM agent loop strictly scoped to the verified JWT's tenant_id and role."""
    return await services.agent_service.run(
        message=payload.message,
        user=user,
        session_id=payload.session_id,
    )
