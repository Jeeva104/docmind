"""Permission-aware RAG pipeline: rewrite -> embed -> native tenant/role retrieve -> prompt -> generate/stream -> cite."""

from collections.abc import AsyncIterator
import json
import logging
import uuid

from app.core.config import Settings
from app.prompts import load_prompt
from app.schemas.auth import AuthenticatedUser
from app.schemas.chat import ChatResponse, SourceCitation
from app.services.audit import AuditService
from app.services.embeddings import EmbeddingProvider
from app.services.llm import LLMMessage, LLMProvider
from app.services.memory import ConversationTurn, SessionMemory
from app.services.vectorstore import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

_NO_CONTEXT_MESSAGE = (
    "I could not find enough information in the uploaded documents to answer that question."
)


def build_rag_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    system_template: str,
) -> tuple[str, str]:
    """Build prompt-injection-safe system prompt and user prompt with delimited context."""
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        filename = str(chunk.metadata.get("filename", "unknown"))
        page = chunk.metadata.get("page", "?")
        section = chunk.metadata.get("section", "")
        section_tag = f", section: {section}" if section else ""
        context_blocks.append(
            f"[Source {idx}: {filename}, p. {page}{section_tag} | score={chunk.score:.2f}]\n"
            f"{chunk.text}"
        )

    joined_context = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        "<retrieved_context>\n"
        f"{joined_context}\n"
        "</retrieved_context>\n\n"
        f"User Question: {question}\n\n"
        "Answer using ONLY the facts inside <retrieved_context> and include inline citations."
    )
    return system_template, user_prompt


def chunks_to_citations(chunks: list[RetrievedChunk], max_snippet_chars: int = 240) -> list[SourceCitation]:
    """Convert retrieved vector chunks into API SourceCitation models."""
    citations: list[SourceCitation] = []
    for chunk in chunks:
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > max_snippet_chars:
            snippet = f"{snippet[:max_snippet_chars - 3]}..."
        page_raw = chunk.metadata.get("page")
        page = int(page_raw) if page_raw is not None else None
        citations.append(
            SourceCitation(
                doc_id=chunk.metadata.get("doc_id"),
                filename=str(chunk.metadata.get("filename", "unknown")),
                page=page,
                snippet=snippet,
                score=chunk.score,
            )
        )
    return citations


class RAGService:
    """Handles tenant- and role-isolated conversational RAG retrieval, rewriting, generation, and SSE streaming."""

    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        llm_provider: LLMProvider,
        memory: SessionMemory,
        audit_service: AuditService | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_provider
        self._vector_store = vector_store
        self._llm = llm_provider
        self._memory = memory
        self._audit = audit_service

    async def rewrite_query(self, question: str, history: list[ConversationTurn]) -> str:
        """Rewrite a follow-up question into a standalone search query when history exists."""
        if not history:
            return question

        rewrite_prompt = load_prompt(self._settings.prompts_dir, "query_rewrite.v1.md")
        formatted_history = "\n".join(
            f"{turn.role.capitalize()}: {turn.content}" for turn in history[-6:]
        )
        messages = [
            LLMMessage(
                role="user",
                content=(
                    f"Conversation History:\n{formatted_history}\n\n"
                    f"Follow-up Question: {question}\n\n"
                    "Standalone Search Query:"
                ),
            )
        ]
        try:
            rewritten = await self._llm.generate(
                messages=messages,
                system_prompt=rewrite_prompt,
                temperature=0.0,
            )
            cleaned = rewritten.strip().strip('"').strip("'")
            if cleaned:
                logger.info(
                    "Rewrote follow-up query",
                    extra={"extra_data": {"original": question, "rewritten": cleaned}},
                )
                return cleaned
        except Exception:
            logger.warning("Query rewrite failed; falling back to original question", exc_info=True)
        return question

    async def retrieve(
        self,
        query: str,
        *,
        user: AuthenticatedUser,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Embed query and retrieve chunks filtered inside VectorStore by verified tenant_id and role."""
        k = top_k or self._settings.rag_top_k
        query_vector = await self._embeddings.aembed_query(query)
        raw_chunks = await self._vector_store.aquery(
            embedding=query_vector,
            tenant_id=user.tenant_id,
            role=user.role,
            top_k=k,
            doc_ids=doc_ids,
        )
        filtered = [c for c in raw_chunks if c.score >= self._settings.rag_score_threshold]
        return filtered

    def _prepare_messages(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[ConversationTurn],
    ) -> tuple[str, list[LLMMessage]]:
        system_template = load_prompt(self._settings.prompts_dir, "rag_system.v1.md")
        system_prompt, user_prompt = build_rag_prompt(question, chunks, system_template)

        messages: list[LLMMessage] = [
            LLMMessage(role=turn.role, content=turn.content)
            for turn in history
        ]
        messages.append(LLMMessage(role="user", content=user_prompt))
        return system_prompt, messages

    def _record_audit(
        self,
        *,
        event_type: str,
        user: AuthenticatedUser,
        question: str,
        chunks: list[RetrievedChunk],
        status: str = "success",
    ) -> None:
        if self._audit is None:
            return
        self._audit.record(
            event_type=event_type,  # type: ignore[arg-type]
            username=user.username,
            tenant_id=user.tenant_id,
            role=user.role,
            query=question,
            retrieved_doc_ids=[str(c.metadata.get("doc_id", "")) for c in chunks if c.metadata.get("doc_id")],
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            status=status,  # type: ignore[arg-type]
        )

    async def answer(
        self,
        question: str,
        *,
        user: AuthenticatedUser,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        session_id: str | None = None,
    ) -> ChatResponse:
        """Execute tenant+role-isolated RAG pipeline and persist turn to scoped session memory."""
        sid = session_id or str(uuid.uuid4())
        history = self._memory.get_history(sid, tenant_id=user.tenant_id, username=user.username)

        search_query = await self.rewrite_query(question, history)
        chunks = await self.retrieve(search_query, user=user, doc_ids=doc_ids, top_k=top_k)

        if not chunks:
            self._memory.append(sid, "user", question, tenant_id=user.tenant_id, username=user.username)
            self._memory.append(sid, "assistant", _NO_CONTEXT_MESSAGE, tenant_id=user.tenant_id, username=user.username)
            self._record_audit(event_type="rag_chat", user=user, question=question, chunks=[])
            return ChatResponse(answer=_NO_CONTEXT_MESSAGE, sources=[], session_id=sid)

        system_prompt, messages = self._prepare_messages(question, chunks, history)
        answer_text = await self._llm.generate(messages=messages, system_prompt=system_prompt)
        if not answer_text:
            answer_text = _NO_CONTEXT_MESSAGE

        self._memory.append(sid, "user", question, tenant_id=user.tenant_id, username=user.username)
        self._memory.append(sid, "assistant", answer_text, tenant_id=user.tenant_id, username=user.username)
        self._record_audit(event_type="rag_chat", user=user, question=question, chunks=chunks)

        return ChatResponse(
            answer=answer_text,
            sources=chunks_to_citations(chunks),
            session_id=sid,
        )

    async def stream_answer(
        self,
        question: str,
        *,
        user: AuthenticatedUser,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) for metadata/sources, tokens, and completion."""
        sid = session_id or str(uuid.uuid4())
        history = self._memory.get_history(sid, tenant_id=user.tenant_id, username=user.username)

        search_query = await self.rewrite_query(question, history)
        chunks = await self.retrieve(search_query, user=user, doc_ids=doc_ids, top_k=top_k)
        citations = chunks_to_citations(chunks)

        yield _sse_event(
            "sources",
            {
                "session_id": sid,
                "rewritten_query": search_query,
                "sources": [c.model_dump() for c in citations],
            },
        )

        if not chunks:
            self._memory.append(sid, "user", question, tenant_id=user.tenant_id, username=user.username)
            self._memory.append(sid, "assistant", _NO_CONTEXT_MESSAGE, tenant_id=user.tenant_id, username=user.username)
            self._record_audit(event_type="rag_stream", user=user, question=question, chunks=[])
            yield _sse_event("token", {"text": _NO_CONTEXT_MESSAGE})
            yield _sse_event("done", {"session_id": sid})
            return

        system_prompt, messages = self._prepare_messages(question, chunks, history)
        collected: list[str] = []
        try:
            async for token in self._llm.stream(messages=messages, system_prompt=system_prompt):
                collected.append(token)
                yield _sse_event("token", {"text": token})
        except Exception as exc:
            logger.exception("Streaming generation failed")
            self._record_audit(
                event_type="rag_stream",
                user=user,
                question=question,
                chunks=chunks,
                status="error",
            )
            yield _sse_event("error", {"message": str(exc)})
            return

        full_answer = "".join(collected).strip() or _NO_CONTEXT_MESSAGE
        self._memory.append(sid, "user", question, tenant_id=user.tenant_id, username=user.username)
        self._memory.append(sid, "assistant", full_answer, tenant_id=user.tenant_id, username=user.username)
        self._record_audit(event_type="rag_stream", user=user, question=question, chunks=chunks)
        yield _sse_event("done", {"session_id": sid})


def _sse_event(event_name: str, data: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
