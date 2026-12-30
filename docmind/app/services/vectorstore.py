"""Vector store interface and persistent ChromaDB implementation with native tenant/role filtering."""

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.schemas.auth import VALID_ROLES


@dataclass(slots=True)
class VectorChunk:
    """A text chunk with its embedding and metadata ready for storage."""

    chunk_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunk:
    """A chunk returned from similarity search or document lookup."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_scope(tenant_id: str, role: str | None = None) -> None:
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id is required for vector store access.")
    if role is not None and role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}' for vector store access.")


class VectorStore(ABC):
    """Abstract interface for permission-aware vector databases (Chroma, FAISS, Qdrant, etc.)."""

    @abstractmethod
    def add(self, chunks: list[VectorChunk]) -> None:
        """Upsert vector chunks into the store."""

    @abstractmethod
    def query(
        self,
        embedding: list[float],
        *,
        tenant_id: str,
        role: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return top_k chunks filtered natively by tenant_id and role."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str, *, tenant_id: str) -> int:
        """Delete all chunks belonging to doc_id within tenant_id and return count removed."""

    @abstractmethod
    def get_by_doc_id(self, doc_id: str, *, tenant_id: str, role: str) -> list[RetrievedChunk]:
        """Fetch chunks for a document filtered natively by tenant_id and role."""

    async def aadd(self, chunks: list[VectorChunk]) -> None:
        await asyncio.to_thread(self.add, chunks)

    async def aquery(
        self,
        embedding: list[float],
        *,
        tenant_id: str,
        role: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        return await asyncio.to_thread(
            self.query,
            embedding,
            tenant_id=tenant_id,
            role=role,
            top_k=top_k,
            doc_ids=doc_ids,
        )

    async def adelete_by_doc_id(self, doc_id: str, *, tenant_id: str) -> int:
        return await asyncio.to_thread(self.delete_by_doc_id, doc_id, tenant_id=tenant_id)

    async def aget_by_doc_id(
        self,
        doc_id: str,
        *,
        tenant_id: str,
        role: str,
    ) -> list[RetrievedChunk]:
        return await asyncio.to_thread(
            self.get_by_doc_id,
            doc_id,
            tenant_id=tenant_id,
            role=role,
        )


class ChromaVectorStore(VectorStore):
    """Persistent ChromaDB vector store using cosine similarity and native metadata where-filters."""

    def __init__(self, persist_dir: Path, collection_name: str = "docmind_chunks") -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[VectorChunk]) -> None:
        if not chunks:
            return
        for chunk in chunks:
            if not chunk.metadata.get("tenant_id"):
                raise ValueError("Refusing to index chunk without tenant_id metadata.")
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=[c.embedding for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )

    def query(
        self,
        embedding: list[float],
        *,
        tenant_id: str,
        role: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        _validate_scope(tenant_id, role)
        total = self._collection.count()
        if total == 0:
            return []

        conditions: list[dict[str, Any]] = [
            {"tenant_id": {"$eq": tenant_id}},
            {f"role_{role}": {"$eq": True}},
        ]
        if doc_ids:
            conditions.append(
                {"doc_id": {"$eq": doc_ids[0]}}
                if len(doc_ids) == 1
                else {"doc_id": {"$in": doc_ids}}
            )

        where: dict[str, Any] = {"$and": conditions}
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metadatas, distances):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    score=round(score, 4),
                    metadata=meta or {},
                )
            )
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks

    def delete_by_doc_id(self, doc_id: str, *, tenant_id: str) -> int:
        _validate_scope(tenant_id)
        where = {"$and": [{"doc_id": {"$eq": doc_id}}, {"tenant_id": {"$eq": tenant_id}}]}
        existing = self._collection.get(where=where, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        return len(ids)

    def get_by_doc_id(self, doc_id: str, *, tenant_id: str, role: str) -> list[RetrievedChunk]:
        _validate_scope(tenant_id, role)
        where = {
            "$and": [
                {"doc_id": {"$eq": doc_id}},
                {"tenant_id": {"$eq": tenant_id}},
                {f"role_{role}": {"$eq": True}},
            ]
        }
        existing = self._collection.get(where=where, include=["documents", "metadatas"])
        ids = existing.get("ids") or []
        docs = existing.get("documents") or []
        metadatas = existing.get("metadatas") or []

        chunks = [
            RetrievedChunk(
                chunk_id=cid,
                text=text,
                score=1.0,
                metadata=meta or {},
            )
            for cid, text, meta in zip(ids, docs, metadatas)
        ]
        chunks.sort(key=lambda c: int(c.metadata.get("chunk_index", 0)))
        return chunks
