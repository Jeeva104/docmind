"""Map-reduce document summarization tool."""

import asyncio
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.prompts import load_prompt
from app.services.document_registry import DocumentRegistry
from app.services.llm import LLMMessage, LLMProvider
from app.services.tools.base import BaseTool
from app.services.vectorstore import RetrievedChunk, VectorStore

_MAP_BATCH_MAX_CHARS = 4500


class SummarizeDocumentArgs(BaseModel):
    """Arguments for summarize_document."""

    doc_id: str = Field(..., min_length=1, description="The UUID of the document to summarize.")


def _group_chunks_into_batches(
    chunks: list[RetrievedChunk],
    max_chars: int = _MAP_BATCH_MAX_CHARS,
) -> list[str]:
    batches: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for chunk in chunks:
        page = chunk.metadata.get("page", "?")
        piece = f"[Page {page}]\n{chunk.text}"
        if current_parts and current_len + len(piece) > max_chars:
            batches.append("\n\n".join(current_parts))
            current_parts = [piece]
            current_len = len(piece)
        else:
            current_parts.append(piece)
            current_len += len(piece)

    if current_parts:
        batches.append("\n\n".join(current_parts))
    return batches


class SummarizeDocumentTool(BaseTool):
    """Summarizes an entire indexed document using a map-reduce LLM pipeline."""

    name = "summarize_document"
    description = (
        "Generate a comprehensive summary of an indexed document by its doc_id using map-reduce "
        "across its stored chunks. Use list_documents first if you need to find the doc_id."
    )
    args_schema = SummarizeDocumentArgs

    def __init__(
        self,
        vector_store: VectorStore,
        registry: DocumentRegistry,
        llm_provider: LLMProvider,
        prompts_dir: Path,
    ) -> None:
        self._vector_store = vector_store
        self._registry = registry
        self._llm = llm_provider
        self._prompts_dir = prompts_dir

    async def run(self, args: SummarizeDocumentArgs) -> dict[str, Any]:
        doc = self._registry.get(args.doc_id)
        if doc is None:
            raise ValueError(f"Document '{args.doc_id}' was not found.")

        chunks = await self._vector_store.aget_by_doc_id(args.doc_id)
        if not chunks:
            raise ValueError(f"Document '{args.doc_id}' has no indexed chunks.")

        batches = _group_chunks_into_batches(chunks)
        map_prompt = load_prompt(self._prompts_dir, "summarize_map.v1.md")
        semaphore = asyncio.Semaphore(3)

        async def _summarize_batch(batch_text: str) -> str:
            async with semaphore:
                return await self._llm.generate(
                    messages=[
                        LLMMessage(
                            role="user",
                            content=f"<document_excerpt>\n{batch_text}\n</document_excerpt>",
                        )
                    ],
                    system_prompt=map_prompt,
                    temperature=0.2,
                )

        partial_summaries = await asyncio.gather(*[_summarize_batch(b) for b in batches])

        if len(partial_summaries) == 1:
            final_summary = partial_summaries[0]
        else:
            reduce_prompt = load_prompt(self._prompts_dir, "summarize_reduce.v1.md")
            combined = "\n\n---\n\n".join(
                f"Section {idx}:\n{summary}" for idx, summary in enumerate(partial_summaries, start=1)
            )
            final_summary = await self._llm.generate(
                messages=[
                    LLMMessage(
                        role="user",
                        content=f"<section_summaries>\n{combined}\n</section_summaries>",
                    )
                ],
                system_prompt=reduce_prompt,
                temperature=0.2,
            )

        return {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "page_count": doc.page_count,
            "chunk_count": len(chunks),
            "batches_processed": len(batches),
            "summary": final_summary,
        }
