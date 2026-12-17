"""Embedding provider interface and sentence-transformers implementation."""

from abc import ABC, abstractmethod
import asyncio
import logging

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding models."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output embedding vectors."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks synchronously."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query synchronously."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Run CPU/GPU-bound document embedding in a worker threadpool."""
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, query: str) -> list[float]:
        """Run CPU/GPU-bound query embedding in a worker threadpool."""
        return await asyncio.to_thread(self.embed_query, query)


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local embedding provider backed by sentence-transformers."""

    # BAAI/bge-* models use this prefix on queries for asymmetric retrieval.
    _BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self._dimension = int(dim_fn())
        self._use_bge_prefix = "bge" in model_name.lower()
        logger.info("Loaded embedding model %s (dim=%d)", model_name, self._dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        text = f"{self._BGE_QUERY_PREFIX}{query}" if self._use_bge_prefix else query
        vector = self._model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
