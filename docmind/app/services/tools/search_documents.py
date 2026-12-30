"""Tool for permission-aware semantic search over uploaded documents."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.services.rag import RAGService
from app.services.tools.base import BaseTool, ToolContext


class SearchDocumentsArgs(BaseModel):
    """Arguments for search_documents (tenant/role cannot be supplied by caller)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, description="Natural language search query.")
    doc_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict search to.",
    )
    top_k: int | None = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of matching chunks to return.",
    )


class SearchDocumentsTool(BaseTool):
    """Searches indexed documents filtered strictly by the caller's verified tenant_id and role."""

    name = "search_documents"
    description = (
        "Search uploaded documents using semantic similarity to find relevant passages, "
        "facts, figures, or quotes along with filename, page number, and relevance score."
    )
    args_schema = SearchDocumentsArgs

    def __init__(self, rag_service: RAGService) -> None:
        self._rag = rag_service

    async def run(
        self,
        args: SearchDocumentsArgs,
        context: ToolContext | None = None,
    ) -> dict[str, Any]:
        if context is None:
            raise ValueError("Authenticated context is required for search_documents.")
        chunks = await self._rag.retrieve(
            query=args.query,
            user=context.user,
            doc_ids=args.doc_ids,
            top_k=args.top_k,
        )
        for chunk in chunks:
            doc_id = chunk.metadata.get("doc_id")
            if doc_id:
                context.retrieved_doc_ids.append(str(doc_id))
            context.retrieved_chunk_ids.append(chunk.chunk_id)

        return {
            "query": args.query,
            "match_count": len(chunks),
            "results": [
                {
                    "doc_id": c.metadata.get("doc_id"),
                    "filename": c.metadata.get("filename", "unknown"),
                    "page": c.metadata.get("page"),
                    "section": c.metadata.get("section", ""),
                    "score": c.score,
                    "content": c.text,
                }
                for c in chunks
            ],
        }
