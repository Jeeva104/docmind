"""Tool to list indexed documents accessible to the authenticated user."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from app.services.document_registry import DocumentRegistry
from app.services.tools.base import BaseTool, ToolContext


class ListDocumentsArgs(BaseModel):
    """No arguments accepted for list_documents."""

    model_config = ConfigDict(extra="forbid")


class ListDocumentsTool(BaseTool):
    """Lists indexed documents scoped strictly to the caller's verified tenant_id and role."""

    name = "list_documents"
    description = "List all indexed documents available to the current user, including their doc_id and filename."
    args_schema = ListDocumentsArgs

    def __init__(self, registry: DocumentRegistry) -> None:
        self._registry = registry

    async def run(
        self,
        args: ListDocumentsArgs,
        context: ToolContext | None = None,
    ) -> dict[str, Any]:
        if context is None:
            raise ValueError("Authenticated context is required for list_documents.")
        docs = self._registry.list_for_user(context.user.tenant_id, context.user.role)
        return {
            "total": len(docs),
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "page_count": d.page_count,
                    "chunk_count": d.chunk_count,
                    "allowed_roles": d.allowed_roles,
                    "uploaded_at": d.uploaded_at.isoformat(),
                }
                for d in docs
            ],
        }
