"""Tool to list all currently indexed documents."""

from typing import Any

from pydantic import BaseModel

from app.services.document_registry import DocumentRegistry
from app.services.tools.base import BaseTool


class ListDocumentsArgs(BaseModel):
    """No arguments required for list_documents."""


class ListDocumentsTool(BaseTool):
    """Lists all uploaded documents with their doc_id, filename, page_count, and chunk_count."""

    name = "list_documents"
    description = "List all indexed documents available for search or summarization, including their doc_id and filename."
    args_schema = ListDocumentsArgs

    def __init__(self, registry: DocumentRegistry) -> None:
        self._registry = registry

    async def run(self, args: ListDocumentsArgs) -> dict[str, Any]:
        docs = self._registry.list_all()
        return {
            "total": len(docs),
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "page_count": d.page_count,
                    "chunk_count": d.chunk_count,
                    "uploaded_at": d.uploaded_at.isoformat(),
                }
                for d in docs
            ],
        }
