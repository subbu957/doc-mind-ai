"""FAISS vector database module (Phase 4).

Manages creation, insertion, top-k similarity search, document removal with
index rebuilding, and safe JSON + FAISS persistence (never using pickle).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from pydantic import BaseModel, Field

from config import settings
from src.text_chunker import TextChunk

logger = logging.getLogger("documind.vector_store")

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"
STORE_SCHEMA_VERSION = 1


class VectorStoreError(Exception):
    """Raised on FAISS indexing, search, removal, or persistence errors."""


class SearchResult(BaseModel):
    """Represents a retrieved text chunk and its cosine similarity score."""

    chunk: TextChunk
    score: float
    rank: int


class StoreMetadata(BaseModel):
    """Validated JSON metadata stored alongside the FAISS index."""

    schema_version: int = STORE_SCHEMA_VERSION
    dimension: int
    embedding_model: str = ""
    index_sha256: str
    chunks: list[TextChunk] = Field(default_factory=list)


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_trusted_directory(
    directory: Path | str,
    allowed_root: Path | str | None = None,
) -> Path:
    """Validate target directory and prevent path traversal outside trusted root."""
    target = Path(directory).resolve()
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if target != root and root not in target.parents:
            raise VectorStoreError(
                f"Refusing untrusted vector store path outside '{root}': '{target}'."
            )
    return target


class FAISSVectorStore:
    """Searchable FAISS vector store preserving chunk and document metadata."""

    def __init__(
        self,
        dimension: int | None = None,
        embedding_model: str = "",
    ) -> None:
        self.dimension: int | None = dimension
        self.embedding_model: str = embedding_model
        self.index: faiss.IndexFlatIP | None = (
            faiss.IndexFlatIP(dimension) if dimension is not None and dimension > 0 else None
        )
        self.chunks: list[TextChunk] = []

    @property
    def total_vectors(self) -> int:
        """Return the number of vectors currently stored in the FAISS index."""
        return int(self.index.ntotal) if self.index is not None else 0

    def list_document_names(self) -> list[str]:
        """Return sorted unique document names present in the index."""
        return sorted({chunk.document_name for chunk in self.chunks})

    def add_documents(
        self,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> None:
        """Add embedded TextChunk records to the FAISS index."""
        if not chunks:
            return

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)

        if matrix.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding rows ({matrix.shape[0]})."
            )

        vector_dim = int(matrix.shape[1])
        if vector_dim <= 0:
            raise VectorStoreError("Embedding vectors must have positive dimensionality.")

        if self.index is None:
            self.dimension = vector_dim
            self.index = faiss.IndexFlatIP(vector_dim)
        elif self.dimension != vector_dim:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {vector_dim}."
            )

        # Ensure contiguous float32 array for FAISS
        contiguous = np.ascontiguousarray(matrix, dtype=np.float32)
        self.index.add(contiguous)
        self.chunks.extend(chunks)
        logger.info(
            "Added %d vectors to FAISS index (total=%d).",
            len(chunks),
            self.total_vectors,
        )

    def search_similar_chunks(
        self,
        query_embedding: np.ndarray,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Search the FAISS index and return the top-k most similar chunks."""
        k = top_k if top_k is not None else settings.top_k_results
        if k <= 0:
            raise VectorStoreError("top_k must be a positive integer.")

        if self.index is None or self.total_vectors == 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query_vec.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query dimension ({query_vec.shape[1]}) does not match index dimension ({self.dimension})."
            )

        effective_k = min(k, self.total_vectors)
        scores, indices = self.index.search(
            np.ascontiguousarray(query_vec, dtype=np.float32),
            effective_k,
        )

        results: list[SearchResult] = []
        for rank_idx, (vec_idx, score) in enumerate(
            zip(indices[0], scores[0], strict=True),
            start=1,
        ):
            if vec_idx < 0 or vec_idx >= len(self.chunks):
                continue
            results.append(
                SearchResult(
                    chunk=self.chunks[vec_idx],
                    score=float(score),
                    rank=rank_idx,
                )
            )
        return results

    def remove_document(self, document_name: str) -> int:
        """Remove all chunks for `document_name` and rebuild the FAISS index."""
        if not self.chunks or self.index is None:
            return 0

        kept_indices: list[int] = []
        kept_chunks: list[TextChunk] = []
        removed_count = 0

        for idx, chunk in enumerate(self.chunks):
            if chunk.document_name == document_name:
                removed_count += 1
            else:
                kept_indices.append(idx)
                kept_chunks.append(chunk)

        if removed_count == 0:
            return 0

        if not kept_chunks:
            self.chunks = []
            self.index = faiss.IndexFlatIP(self.dimension) if self.dimension else None
            logger.info("Removed '%s' (%d chunks); vector store is now empty.", document_name, removed_count)
            return removed_count

        reconstructed = np.vstack(
            [self.index.reconstruct(i) for i in kept_indices]
        ).astype(np.float32)

        new_index = faiss.IndexFlatIP(self.dimension)
        new_index.add(np.ascontiguousarray(reconstructed, dtype=np.float32))
        self.index = new_index
        self.chunks = kept_chunks
        logger.info(
            "Removed '%s' (%d chunks) and rebuilt FAISS index (remaining=%d).",
            document_name,
            removed_count,
            self.total_vectors,
        )
        return removed_count

    def save(
        self,
        directory: Path | str,
        allowed_root: Path | str | None = None,
    ) -> Path:
        """Persist FAISS index and JSON metadata safely (without pickle)."""
        if self.index is None or self.dimension is None:
            raise VectorStoreError("Cannot save an uninitialized empty vector store.")

        target_dir = _resolve_trusted_directory(directory, allowed_root=allowed_root)
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / INDEX_FILENAME
        metadata_path = target_dir / METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))
        index_hash = _compute_file_sha256(index_path)

        metadata = StoreMetadata(
            schema_version=STORE_SCHEMA_VERSION,
            dimension=self.dimension,
            embedding_model=self.embedding_model,
            index_sha256=index_hash,
            chunks=self.chunks,
        )
        metadata_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved FAISS vector store to '%s'.", target_dir)
        return target_dir

    @classmethod
    def load(
        cls,
        directory: Path | str,
        allowed_root: Path | str | None = None,
    ) -> FAISSVectorStore:
        """Load FAISS index and JSON metadata after verifying path and integrity."""
        target_dir = _resolve_trusted_directory(directory, allowed_root=allowed_root)
        index_path = target_dir / INDEX_FILENAME
        metadata_path = target_dir / METADATA_FILENAME

        if not index_path.is_file() or not metadata_path.is_file():
            raise VectorStoreError(
                f"Vector store files not found in '{target_dir}'."
            )
        if index_path.is_symlink() or metadata_path.is_symlink():
            raise VectorStoreError("Refusing to load symlinked vector store files.")

        try:
            raw_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata = StoreMetadata.model_validate(raw_meta)
        except Exception as exc:
            raise VectorStoreError(f"Invalid vector store metadata: {exc}") from exc

        if metadata.schema_version != STORE_SCHEMA_VERSION:
            raise VectorStoreError(
                f"Unsupported vector store schema version: {metadata.schema_version}."
            )

        actual_hash = _compute_file_sha256(index_path)
        if actual_hash != metadata.index_sha256:
            raise VectorStoreError(
                "FAISS index checksum mismatch; refusing to load potentially tampered or corrupted index."
            )

        loaded_index = faiss.read_index(str(index_path))
        if not isinstance(loaded_index, faiss.IndexFlatIP):
            raise VectorStoreError(
                "Unexpected FAISS index type; expected IndexFlatIP."
            )
        if int(loaded_index.ntotal) != len(metadata.chunks):
            raise VectorStoreError(
                "Vector count mismatch between FAISS index and metadata."
            )

        store = cls(
            dimension=metadata.dimension,
            embedding_model=metadata.embedding_model,
        )
        store.index = loaded_index
        store.chunks = metadata.chunks
        logger.info("Loaded FAISS vector store from '%s' (%d vectors).", target_dir, store.total_vectors)
        return store


# ---------------------------------------------------------------------------
# Reusable top-level Phase 4 API functions
# ---------------------------------------------------------------------------

def create_vector_store(
    dimension: int | None = None,
    embedding_model: str = "",
) -> FAISSVectorStore:
    """Create a new empty FAISSVectorStore."""
    return FAISSVectorStore(dimension=dimension, embedding_model=embedding_model)


def add_documents(
    store: FAISSVectorStore,
    chunks: Sequence[TextChunk],
    embeddings: np.ndarray,
) -> FAISSVectorStore:
    """Add embedded chunks into an existing FAISSVectorStore and return it."""
    store.add_documents(chunks, embeddings)
    return store


def search_similar_chunks(
    store: FAISSVectorStore,
    query_embedding: np.ndarray,
    top_k: int | None = None,
) -> list[SearchResult]:
    """Retrieve the top-k most similar chunks from the vector store."""
    return store.search_similar_chunks(query_embedding, top_k=top_k)


def remove_document(store: FAISSVectorStore, document_name: str) -> FAISSVectorStore:
    """Remove a document by filename and rebuild the FAISS index."""
    store.remove_document(document_name)
    return store


def save_vector_store(
    store: FAISSVectorStore,
    directory: Path | str,
    allowed_root: Path | str | None = None,
) -> Path:
    """Persist the vector store safely using FAISS binary + JSON metadata."""
    return store.save(directory, allowed_root=allowed_root)


def load_vector_store(
    directory: Path | str,
    allowed_root: Path | str | None = None,
) -> FAISSVectorStore:
    """Load a persisted vector store after path and SHA-256 verification."""
    return FAISSVectorStore.load(directory, allowed_root=allowed_root)


def get_vector_store_stats(store: FAISSVectorStore) -> dict[str, Any]:
    """Return summary metrics for UI display."""
    return {
        "total_vectors": store.total_vectors,
        "dimension": store.dimension,
        "documents": store.list_document_names(),
    }
