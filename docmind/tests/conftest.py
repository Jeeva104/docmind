"""Shared fixtures and deterministic test doubles for DocMind tests."""

from collections import deque
from collections.abc import AsyncIterator
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any

import pytest

# Ensure module-level app import in app.main succeeds during test collection
os.environ.setdefault("GEMINI_API_KEY", "test-key-for-pytest")
os.environ.setdefault("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes-long")

from app.core.config import Settings  # noqa: E402
from app.schemas.auth import VALID_ROLES  # noqa: E402
from app.services.embeddings import EmbeddingProvider  # noqa: E402
from app.services.llm import LLMMessage, LLMProvider, LLMResponse  # noqa: E402
from app.services.tools.base import ToolDeclaration  # noqa: E402
from app.services.vectorstore import RetrievedChunk, VectorChunk, VectorStore  # noqa: E402


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic keyword-hashed embedding provider for fast offline tests."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self._dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_text(query)


class InMemoryVectorStore(VectorStore):
    """Pure-Python cosine similarity vector store enforcing pre-top_k tenant & role filters."""

    def __init__(self) -> None:
        self._chunks: dict[str, VectorChunk] = {}

    def add(self, chunks: list[VectorChunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

    def add_untagged_raw(self, chunk: VectorChunk) -> None:
        """Test helper simulating legacy untagged chunks in the store."""
        self._chunks[chunk.chunk_id] = chunk

    @staticmethod
    def _matches_acl(meta: dict[str, Any], tenant_id: str, role: str) -> bool:
        if not tenant_id or role not in VALID_ROLES:
            return False
        return meta.get("tenant_id") == tenant_id and meta.get(f"role_{role}") is True

    def query(
        self,
        embedding: list[float],
        *,
        tenant_id: str,
        role: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for chunk in self._chunks.values():
            if not self._matches_acl(chunk.metadata, tenant_id, role):
                continue
            if doc_ids and chunk.metadata.get("doc_id") not in doc_ids:
                continue
            score = sum(a * b for a, b in zip(embedding, chunk.embedding))
            scored.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=round(max(0.0, min(1.0, score)), 4),
                    metadata=dict(chunk.metadata),
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def delete_by_doc_id(self, doc_id: str, *, tenant_id: str) -> int:
        to_delete = [
            cid
            for cid, c in self._chunks.items()
            if c.metadata.get("doc_id") == doc_id and c.metadata.get("tenant_id") == tenant_id
        ]
        for cid in to_delete:
            del self._chunks[cid]
        return len(to_delete)

    def get_by_doc_id(self, doc_id: str, *, tenant_id: str, role: str) -> list[RetrievedChunk]:
        items = [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                score=1.0,
                metadata=dict(c.metadata),
            )
            for c in self._chunks.values()
            if c.metadata.get("doc_id") == doc_id and self._matches_acl(c.metadata, tenant_id, role)
        ]
        items.sort(key=lambda c: int(c.metadata.get("chunk_index", 0)))
        return items


class FakeLLMProvider(LLMProvider):
    """Scriptable mock LLM recording all prompts and returning queued responses."""

    def __init__(
        self,
        generate_responses: list[str] | None = None,
        tool_responses: list[LLMResponse] | None = None,
    ) -> None:
        self.generate_queue = deque(generate_responses or ["Mocked grounded answer."])
        self.tool_queue = deque(tool_responses or [])
        self.recorded_generate_calls: list[dict[str, Any]] = []
        self.recorded_tool_calls: list[dict[str, Any]] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> str:
        self.recorded_generate_calls.append(
            {
                "messages": list(messages),
                "system_prompt": system_prompt,
                "temperature": temperature,
            }
        )
        if self.generate_queue:
            return self.generate_queue.popleft()
        return "Mocked grounded answer."

    async def stream(
        self,
        messages: list[LLMMessage],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        text = await self.generate(messages, system_prompt, temperature)
        for word in text.split(" "):
            yield f"{word} "

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDeclaration],
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.recorded_tool_calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "system_prompt": system_prompt,
            }
        )
        if self.tool_queue:
            return self.tool_queue.popleft()
        return LLMResponse(text="Mocked agent final answer.")


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Isolated settings rooted in pytest tmp_path."""
    return Settings(
        gemini_api_key="test-key-for-pytest",
        jwt_secret="test-jwt-secret-key-at-least-32-bytes-long",
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
        rag_score_threshold=0.05,
        rate_limit_requests=100,
        rate_limit_window_seconds=60,
    )


async def login_as(client, username: str, password: str) -> dict[str, str]:
    """Authenticate test client and return Authorization header dict."""
    res = await client.post("/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def make_sample_pdf(path: Path, pages: list[str]) -> Path:
    """Create a real multi-page PDF file using reportlab for ingestion tests."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=letter)
    for page_text in pages:
        y = 740
        for line in page_text.split("\n"):
            c.drawString(50, y, line)
            y -= 18
        c.showPage()
    c.save()
    return path
