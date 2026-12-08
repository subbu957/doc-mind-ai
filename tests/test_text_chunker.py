"""Phase 3 tests for text chunking and embedding generation."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.embeddings import EmbeddingError, EmbeddingService
from src.text_chunker import TextChunker, chunk_text_pages


class FakeSentenceTransformer:
    """Deterministic lightweight embedder for fast offline unit tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.encode_calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        _ = (batch_size, show_progress_bar, convert_to_numpy)
        self.encode_calls.append(list(texts))
        vectors = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
            rng = np.random.default_rng(seed)
            vectors.append(rng.standard_normal(self.dimension, dtype=np.float32))
        return np.vstack(vectors)


def test_chunk_text_pages_splits_and_preserves_metadata() -> None:
    """Verify chunk size splitting, unique chunk IDs, filename, and page numbers."""
    long_text_p1 = " ".join([f"Sentence {i} discusses neural retrieval." for i in range(45)])
    long_text_p2 = " ".join([f"Paragraph {i} explains FAISS indexing." for i in range(30)])
    pages = [
        {"document_name": "rag_paper.pdf", "page_number": 1, "text": long_text_p1},
        {"document_name": "rag_paper.pdf", "page_number": 2, "text": long_text_p2},
    ]

    chunks = chunk_text_pages(pages, chunk_size=800, chunk_overlap=150)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.text) <= 800
        assert chunk.document_name == "rag_paper.pdf"
        assert chunk.page_number in {1, 2}
        assert chunk.chunk_id.startswith("rag_paper.pdf::p")

    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_overlap_shares_boundary_text() -> None:
    """Verify adjacent chunks from the same page share overlapping characters."""
    repeated_words = " ".join(f"word{i:03d}" for i in range(180))
    pages = [{"document_name": "overlap.pdf", "page_number": 1, "text": repeated_words}]

    chunks = TextChunker(chunk_size=300, chunk_overlap=80).chunk_pages(pages)
    assert len(chunks) >= 2

    tail_of_first = chunks[0].text[-40:]
    assert tail_of_first in chunks[1].text


def test_chunker_handles_empty_pages_and_invalid_settings() -> None:
    """Verify empty inputs return empty chunks and invalid bounds raise ValueError."""
    assert chunk_text_pages([]) == []
    assert chunk_text_pages([{"document_name": "empty.pdf", "page_number": 1, "text": "   "}]) == []

    with pytest.raises(ValueError, match="chunk_overlap"):
        TextChunker(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="positive"):
        TextChunker(chunk_size=0, chunk_overlap=0)


def test_embedding_service_dimensions_normalization_and_deduplication() -> None:
    """Verify vector dimensions, unit normalization, and duplicate cache hits."""
    fake_model = FakeSentenceTransformer(dimension=384)
    service = EmbeddingService(
        model_name="fake-mini-lm",
        model_loader=lambda _name: fake_model,
    )

    chunks = chunk_text_pages(
        [
            {
                "document_name": "doc.pdf",
                "page_number": 1,
                "text": "DocuMind AI retrieves relevant PDF chunks.",
            },
            {
                "document_name": "doc.pdf",
                "page_number": 2,
                "text": "FAISS performs fast dense vector similarity search.",
            },
        ],
        chunk_size=800,
        chunk_overlap=150,
    )

    vectors = service.embed_chunks(chunks)
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert service.embedding_dimension == 384
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert service.last_computed_count == 2
    assert len(fake_model.encode_calls) == 1

    # Re-embedding identical chunks should hit cache with zero model.encode calls
    cached_vectors = service.embed_chunks(chunks)
    assert np.allclose(vectors, cached_vectors)
    assert service.last_cache_hits == 2
    assert service.last_computed_count == 0
    assert len(fake_model.encode_calls) == 1


def test_embedding_service_handles_empty_and_query_errors() -> None:
    """Verify empty text inputs raise clear EmbeddingError exceptions."""
    fake_model = FakeSentenceTransformer(dimension=16)
    service = EmbeddingService(model_loader=lambda _name: fake_model)

    empty_matrix = service.embed_texts([])
    assert empty_matrix.size == 0

    with pytest.raises(EmbeddingError, match="empty"):
        service.embed_texts(["valid", "   "])

    with pytest.raises(EmbeddingError, match="empty"):
        service.embed_query("   ")

    q_vec = service.embed_query("What is FAISS?")
    assert q_vec.shape == (16,)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)
