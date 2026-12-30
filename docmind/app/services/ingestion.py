"""Permission-aware document ingestion pipeline: validate -> dedupe -> tag -> chunk -> embed -> index."""

import asyncio
from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import uuid

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import (
    DocumentNotFoundError,
    ForbiddenError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from app.schemas.auth import (
    AuthenticatedUser,
    Role,
    UPLOAD_DELETE_ROLES,
    VALID_ROLES,
)
from app.schemas.documents import DeleteDocumentResponse, DocumentInfo, UploadItemResult
from app.services.audit import AuditService
from app.services.chunking import chunk_pages
from app.services.document_registry import DocumentRegistry
from app.services.embeddings import EmbeddingProvider
from app.services.loaders import SUPPORTED_EXTENSIONS, load_document
from app.services.vectorstore import VectorChunk, VectorStore

logger = logging.getLogger(__name__)


def parse_allowed_roles(raw_roles: str | list[str] | None) -> list[Role]:
    """Validate and normalize allowed_roles for a newly uploaded document."""
    if raw_roles is None:
        return list(VALID_ROLES)

    if isinstance(raw_roles, str):
        parts = [p.strip().lower() for p in raw_roles.split(",") if p.strip()]
    else:
        parts = [p.strip().lower() for p in raw_roles if p.strip()]

    if not parts:
        return list(VALID_ROLES)

    invalid = [r for r in parts if r not in VALID_ROLES]
    if invalid:
        raise ValidationError(
            f"Invalid role(s): {', '.join(invalid)}. Allowed roles: {', '.join(VALID_ROLES)}."
        )
    # Preserve canonical role order without duplicates
    return [r for r in VALID_ROLES if r in parts]


class IngestionService:
    """Coordinates tenant-isolated document validation, chunking, embedding, and vector storage."""

    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        registry: DocumentRegistry,
        audit_service: AuditService | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_provider
        self._vector_store = vector_store
        self._registry = registry
        self._audit = audit_service
        self._settings.upload_dir.mkdir(parents=True, exist_ok=True)

    async def ingest_files(
        self,
        files: list[UploadFile],
        *,
        user: AuthenticatedUser,
        allowed_roles: list[Role] | None = None,
    ) -> list[UploadItemResult]:
        if user.role not in UPLOAD_DELETE_ROLES:
            raise ForbiddenError(f"Role '{user.role}' is not permitted to upload documents.")
        if not files:
            raise ValidationError("At least one file must be provided.")

        resolved_roles = allowed_roles if allowed_roles is not None else list(VALID_ROLES)
        if not resolved_roles or any(r not in VALID_ROLES for r in resolved_roles):
            raise ValidationError("At least one valid role must be specified.")

        results: list[UploadItemResult] = []
        for upload in files:
            results.append(await self._ingest_single(upload, user=user, allowed_roles=resolved_roles))
        return results

    async def _ingest_single(
        self,
        upload: UploadFile,
        *,
        user: AuthenticatedUser,
        allowed_roles: list[Role],
    ) -> UploadItemResult:
        raw_name = upload.filename or "untitled"
        safe_name = Path(raw_name).name
        ext = Path(safe_name).suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedMediaTypeError(
                f"Unsupported file type '{ext}' for '{safe_name}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )

        content = await upload.read()
        if not content:
            raise ValidationError(f"File '{safe_name}' is empty.")

        if len(content) > self._settings.max_upload_size_bytes:
            raise PayloadTooLargeError(
                f"File '{safe_name}' exceeds maximum size of {self._settings.max_upload_size_mb} MB."
            )

        content_hash = hashlib.sha256(content).hexdigest()
        existing = self._registry.find_by_hash(content_hash, tenant_id=user.tenant_id)
        if existing is not None:
            logger.info(
                "Skipping duplicate upload within tenant",
                extra={
                    "extra_data": {
                        "tenant_id": user.tenant_id,
                        "filename": safe_name,
                        "existing_doc_id": existing.doc_id,
                    }
                },
            )
            return UploadItemResult(
                doc_id=existing.doc_id,
                filename=existing.filename,
                chunk_count=existing.chunk_count,
                status="duplicate",
                tenant_id=existing.tenant_id,
                allowed_roles=existing.allowed_roles,
                message=f"Duplicate of already indexed document '{existing.filename}'.",
            )

        doc_id = str(uuid.uuid4())
        stored_path = self._stored_file_path(user.tenant_id, doc_id, safe_name)
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(stored_path.write_bytes, content)

        try:
            pages = await asyncio.to_thread(load_document, stored_path)
            if not pages:
                raise ValidationError(f"No readable text could be extracted from '{safe_name}'.")

            chunks = chunk_pages(
                pages,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            if not chunks:
                raise ValidationError(f"Document '{safe_name}' produced zero indexable chunks.")

            texts = [c.text for c in chunks]
            embeddings = await self._embed_in_batches(texts)

            vector_chunks = [
                VectorChunk(
                    chunk_id=f"{user.tenant_id}:{doc_id}:{chunk.chunk_index}",
                    text=chunk.text,
                    embedding=embedding,
                    metadata={
                        "doc_id": doc_id,
                        "tenant_id": user.tenant_id,
                        "uploaded_by": user.username,
                        "role_admin": "admin" in allowed_roles,
                        "role_manager": "manager" in allowed_roles,
                        "role_employee": "employee" in allowed_roles,
                        "allowed_roles": ",".join(allowed_roles),
                        "filename": safe_name,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "section": chunk.section or "",
                    },
                )
                for chunk, embedding in zip(chunks, embeddings)
            ]

            await self._vector_store.aadd(vector_chunks)
        except Exception:
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

        doc_info = DocumentInfo(
            doc_id=doc_id,
            filename=safe_name,
            content_hash=content_hash,
            file_size_bytes=len(content),
            chunk_count=len(chunks),
            page_count=len(pages),
            uploaded_at=datetime.now(timezone.utc),
            tenant_id=user.tenant_id,
            allowed_roles=list(allowed_roles),
            uploaded_by=user.username,
        )
        self._registry.add(doc_info)

        if self._audit is not None:
            self._audit.record(
                event_type="document_upload",
                username=user.username,
                tenant_id=user.tenant_id,
                role=user.role,
                query=f"upload:{safe_name}",
                retrieved_doc_ids=[doc_id],
                retrieved_chunk_ids=[c.chunk_id for c in vector_chunks],
            )

        logger.info(
            "Ingested document",
            extra={
                "extra_data": {
                    "tenant_id": user.tenant_id,
                    "doc_id": doc_id,
                    "filename": safe_name,
                    "allowed_roles": allowed_roles,
                    "pages": len(pages),
                    "chunks": len(chunks),
                }
            },
        )
        return UploadItemResult(
            doc_id=doc_id,
            filename=safe_name,
            chunk_count=len(chunks),
            status="ingested",
            tenant_id=user.tenant_id,
            allowed_roles=list(allowed_roles),
            message=f"Indexed {len(chunks)} chunks across {len(pages)} page(s).",
        )

    async def _embed_in_batches(self, texts: list[str]) -> list[list[float]]:
        batch_size = self._settings.embedding_batch_size
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors = await self._embeddings.aembed_documents(batch)
            all_vectors.extend(vectors)
        return all_vectors

    def _stored_file_path(self, tenant_id: str, doc_id: str, filename: str) -> Path:
        return self._settings.upload_dir / tenant_id / f"{doc_id}_{filename}"

    async def list_documents(self, *, user: AuthenticatedUser) -> list[DocumentInfo]:
        return self._registry.list_for_user(user.tenant_id, user.role)

    async def get_document(self, doc_id: str, *, user: AuthenticatedUser) -> DocumentInfo:
        doc = self._registry.get_for_user(doc_id, user.tenant_id, user.role)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' not found.")
        return doc

    async def delete_document(self, doc_id: str, *, user: AuthenticatedUser) -> DeleteDocumentResponse:
        if user.role not in UPLOAD_DELETE_ROLES:
            raise ForbiddenError(f"Role '{user.role}' is not permitted to delete documents.")

        doc = self._registry.get_for_tenant(doc_id, user.tenant_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' not found.")

        if user.role == "manager" and "manager" not in doc.allowed_roles:
            raise ForbiddenError("Managers cannot delete documents restricted from their role.")

        removed_chunks = await self._vector_store.adelete_by_doc_id(doc_id, tenant_id=user.tenant_id)
        stored_path = self._stored_file_path(user.tenant_id, doc_id, doc.filename)
        if stored_path.exists():
            await asyncio.to_thread(stored_path.unlink, True)
        self._registry.delete_for_tenant(doc_id, user.tenant_id)

        if self._audit is not None:
            self._audit.record(
                event_type="document_delete",
                username=user.username,
                tenant_id=user.tenant_id,
                role=user.role,
                query=f"delete:{doc_id}",
                retrieved_doc_ids=[doc_id],
            )

        logger.info(
            "Deleted document",
            extra={
                "extra_data": {
                    "tenant_id": user.tenant_id,
                    "doc_id": doc_id,
                    "chunks_removed": removed_chunks,
                }
            },
        )
        return DeleteDocumentResponse(
            doc_id=doc_id,
            deleted=True,
            chunks_removed=removed_chunks,
        )
