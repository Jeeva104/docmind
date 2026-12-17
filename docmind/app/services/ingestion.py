"""Document ingestion pipeline: validate -> dedupe -> store -> extract -> chunk -> embed -> index."""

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
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from app.schemas.documents import DeleteDocumentResponse, DocumentInfo, UploadItemResult
from app.services.chunking import chunk_pages
from app.services.document_registry import DocumentRegistry
from app.services.embeddings import EmbeddingProvider
from app.services.loaders import SUPPORTED_EXTENSIONS, load_document
from app.services.vectorstore import VectorChunk, VectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    """Coordinates document validation, chunking, embedding, and vector storage."""

    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        registry: DocumentRegistry,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_provider
        self._vector_store = vector_store
        self._registry = registry
        self._settings.upload_dir.mkdir(parents=True, exist_ok=True)

    async def ingest_files(self, files: list[UploadFile]) -> list[UploadItemResult]:
        if not files:
            raise ValidationError("At least one file must be provided.")
        results: list[UploadItemResult] = []
        for upload in files:
            results.append(await self._ingest_single(upload))
        return results

    async def _ingest_single(self, upload: UploadFile) -> UploadItemResult:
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
        existing = self._registry.find_by_hash(content_hash)
        if existing is not None:
            logger.info(
                "Skipping duplicate upload",
                extra={"extra_data": {"filename": safe_name, "existing_doc_id": existing.doc_id}},
            )
            return UploadItemResult(
                doc_id=existing.doc_id,
                filename=existing.filename,
                chunk_count=existing.chunk_count,
                status="duplicate",
                message=f"Duplicate of already indexed document '{existing.filename}'.",
            )

        doc_id = str(uuid.uuid4())
        stored_path = self._stored_file_path(doc_id, safe_name)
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
                    chunk_id=f"{doc_id}:{chunk.chunk_index}",
                    text=chunk.text,
                    embedding=embedding,
                    metadata={
                        "doc_id": doc_id,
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
        )
        self._registry.add(doc_info)

        logger.info(
            "Ingested document",
            extra={
                "extra_data": {
                    "doc_id": doc_id,
                    "filename": safe_name,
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

    def _stored_file_path(self, doc_id: str, filename: str) -> Path:
        return self._settings.upload_dir / f"{doc_id}_{filename}"

    async def list_documents(self) -> list[DocumentInfo]:
        return self._registry.list_all()

    async def get_document(self, doc_id: str) -> DocumentInfo:
        doc = self._registry.get(doc_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' not found.")
        return doc

    async def delete_document(self, doc_id: str) -> DeleteDocumentResponse:
        doc = self._registry.get(doc_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' not found.")

        removed_chunks = await self._vector_store.adelete_by_doc_id(doc_id)
        stored_path = self._stored_file_path(doc_id, doc.filename)
        if stored_path.exists():
            await asyncio.to_thread(stored_path.unlink, True)
        self._registry.delete(doc_id)

        logger.info(
            "Deleted document",
            extra={"extra_data": {"doc_id": doc_id, "chunks_removed": removed_chunks}},
        )
        return DeleteDocumentResponse(
            doc_id=doc_id,
            deleted=True,
            chunks_removed=removed_chunks,
        )
