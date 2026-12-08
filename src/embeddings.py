"""Sentence Transformers embedding generation module (Phase 3).

Provides lazy model loading, L2-normalized vector generation, and SHA-256
content-based caching so unchanged chunks/documents are never re-embedded
needlessly.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from config import settings
from src.text_chunker import TextChunk

logger = logging.getLogger("documind.embeddings")

_MODEL_CACHE: dict[str, Any] = {}


class EmbeddingError(Exception):
    """Raised when embedding generation fails or receives invalid input."""


def compute_text_hash(text: str) -> str:
    """Return deterministic SHA-256 hex digest for a piece of text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize a 2D array of vectors row-wise to unit L2 length."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def get_embedding_model(model_name: str) -> Any:
    """Load and cache a SentenceTransformer model instance by name."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading SentenceTransformer model '%s'...", model_name)
        try:
            # Prefer local HuggingFace cache first to avoid slow Hub API checks when cached
            model = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            model = SentenceTransformer(model_name)
        _MODEL_CACHE[model_name] = model
        return model
    except Exception as exc:
        logger.exception("Failed to load embedding model '%s'.", model_name)
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}': {exc}"
        ) from exc


class EmbeddingService:
    """Generates normalized vector embeddings with duplicate-avoidance caching."""

    def __init__(
        self,
        model_name: str | None = None,
        model_loader: Callable[[str], Any] | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self._model_loader = model_loader or get_embedding_model
        self.batch_size = batch_size
        self._vector_cache: dict[str, np.ndarray] = {}
        self._model: Any = None
        self._dimension: int | None = None
        self.last_cache_hits: int = 0
        self.last_computed_count: int = 0

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._model_loader(self.model_name)
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the dimensionality of vectors produced by this model."""
        if self._dimension is not None:
            return self._dimension
        model = self._get_model()
        if hasattr(model, "get_sentence_embedding_dimension"):
            dim = model.get_sentence_embedding_dimension()
            if dim is not None:
                self._dimension = int(dim)
                return self._dimension
        sample = self.embed_texts(["dimension probe"])
        self._dimension = int(sample.shape[1])
        return self._dimension

    def clear_cache(self) -> None:
        """Clear the in-memory text-to-embedding cache."""
        self._vector_cache.clear()

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Convert non-empty texts into an L2-normalized float32 NumPy matrix."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(
                    f"Cannot embed empty or whitespace-only text at index {idx}."
                )
            cleaned_texts.append(text.strip())

        hashes = [compute_text_hash(t) for t in cleaned_texts]
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        seen_missing_hashes: dict[str, int] = {}

        cache_hits = 0
        for idx, (text, text_hash) in enumerate(zip(cleaned_texts, hashes, strict=True)):
            if text_hash in self._vector_cache:
                cache_hits += 1
            elif text_hash not in seen_missing_hashes:
                seen_missing_hashes[text_hash] = len(missing_texts)
                missing_indices.append(idx)
                missing_texts.append(text)

        self.last_cache_hits = cache_hits
        self.last_computed_count = len(missing_texts)

        if missing_texts:
            model = self._get_model()
            try:
                encoded = model.encode(
                    missing_texts,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except Exception as exc:
                logger.exception("Embedding encoding failed.")
                raise EmbeddingError(f"Failed to generate embeddings: {exc}") from exc

            normalized = _l2_normalize(np.asarray(encoded, dtype=np.float32))
            if normalized.shape[0] != len(missing_texts):
                raise EmbeddingError(
                    "Embedding model returned an unexpected number of vectors."
                )

            self._dimension = int(normalized.shape[1])
            for m_idx, text_idx in enumerate(missing_indices):
                self._vector_cache[hashes[text_idx]] = normalized[m_idx]

        ordered_vectors = [self._vector_cache[h] for h in hashes]
        return np.vstack(ordered_vectors).astype(np.float32)

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> np.ndarray:
        """Generate embeddings for a sequence of TextChunk instances."""
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return self.embed_texts([chunk.text for chunk in chunks])

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized 1D float32 embedding vector for a user query."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Query text cannot be empty.")
        matrix = self.embed_texts([query.strip()])
        return matrix[0]


def generate_embeddings(
    texts: Sequence[str],
    model_name: str | None = None,
) -> np.ndarray:
    """Convenience function to embed a list of texts."""
    service = EmbeddingService(model_name=model_name)
    return service.embed_texts(texts)


def generate_query_embedding(
    query: str,
    model_name: str | None = None,
) -> np.ndarray:
    """Convenience function to embed a single search query."""
    service = EmbeddingService(model_name=model_name)
    return service.embed_query(query)
