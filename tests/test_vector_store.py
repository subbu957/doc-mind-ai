"""Phase 4 tests for FAISS vector storage, search, removal, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.document_manager import DocumentManager
from src.embeddings import EmbeddingService
from src.text_chunker import TextChunk
from src.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    VectorStoreError,
    add_documents,
    create_vector_store,
    load_vector_store,
    remove_document,
    save_vector_store,
    search_similar_chunks,
)
from tests.test_pdf_processor import build_text_pdf


class KeywordEmbedder:
    """Deterministic semantic-like embedder separating distinct topic axes."""

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        _ = (batch_size, show_progress_bar, convert_to_numpy)
        rows = []
        for text in texts:
            lower = text.lower()
            vec = np.array(
                [
                    1.0 if any(w in lower for w in ("faiss", "vector", "similarity")) else 0.05,
                    1.0 if any(w in lower for w in ("gemini", "llm", "prompt")) else 0.05,
                    1.0 if any(w in lower for w in ("pdf", "pypdf", "page")) else 0.05,
                    0.2,
                ],
                dtype=np.float32,
            )
            rows.append(vec)
        return np.vstack(rows)


def test_vector_store_add_and_top_k_search() -> None:
    """Verify FAISS stores vectors and returns ranked top-k chunks with metadata."""
    embedder = EmbeddingService(model_loader=lambda _name: KeywordEmbedder())
    chunks = [
        TextChunk(
            chunk_id="a.pdf::p1::c0",
            document_name="a.pdf",
            page_number=1,
            chunk_index=0,
            text="FAISS provides fast vector similarity search.",
        ),
        TextChunk(
            chunk_id="b.pdf::p2::c0",
            document_name="b.pdf",
            page_number=2,
            chunk_index=0,
            text="Google Gemini generates grounded answers from prompts.",
        ),
        TextChunk(
            chunk_id="c.pdf::p3::c0",
            document_name="c.pdf",
            page_number=3,
            chunk_index=0,
            text="PyPDF extracts text page by page from PDF files.",
        ),
    ]

    store = create_vector_store(dimension=4, embedding_model="keyword-test")
    vectors = embedder.embed_chunks(chunks)
    add_documents(store, chunks, vectors)
    assert store.total_vectors == 3

    query_vec = embedder.embed_query("How does vector similarity work?")
    results = search_similar_chunks(store, query_vec, top_k=2)

    assert len(results) == 2
    assert results[0].rank == 1
    assert results[0].chunk.document_name == "a.pdf"
    assert results[0].chunk.page_number == 1
    assert results[0].score >= results[1].score


def test_remove_document_rebuilds_index_cleanly() -> None:
    """Removing a document deletes only its chunks and keeps remaining vectors searchable."""
    embedder = EmbeddingService(model_loader=lambda _name: KeywordEmbedder())
    chunks = [
        TextChunk(
            chunk_id="keep.pdf::p1::c0",
            document_name="keep.pdf",
            page_number=1,
            chunk_index=0,
            text="Gemini LLM answers user questions.",
        ),
        TextChunk(
            chunk_id="drop.pdf::p1::c0",
            document_name="drop.pdf",
            page_number=1,
            chunk_index=0,
            text="FAISS vector index details.",
        ),
    ]

    store = create_vector_store(dimension=4)
    add_documents(store, chunks, embedder.embed_chunks(chunks))
    assert store.total_vectors == 2

    remove_document(store, "drop.pdf")
    assert store.total_vectors == 1
    assert store.list_document_names() == ["keep.pdf"]

    results = search_similar_chunks(store, embedder.embed_query("Gemini LLM"), top_k=3)
    assert len(results) == 1
    assert results[0].chunk.document_name == "keep.pdf"


def test_save_and_load_vector_store_safely(tmp_path: Path) -> None:
    """Verify safe JSON + FAISS persistence and rejection of tampered or untrusted paths."""
    embedder = EmbeddingService(model_loader=lambda _name: KeywordEmbedder())
    chunks = [
        TextChunk(
            chunk_id="saved.pdf::p1::c0",
            document_name="saved.pdf",
            page_number=1,
            chunk_index=0,
            text="FAISS vector index persistence without pickle.",
        )
    ]

    store_dir = tmp_path / "vector_store"
    store = create_vector_store(dimension=4, embedding_model="keyword-test")
    add_documents(store, chunks, embedder.embed_chunks(chunks))
    save_vector_store(store, store_dir, allowed_root=tmp_path)

    assert (store_dir / INDEX_FILENAME).is_file()
    assert (store_dir / METADATA_FILENAME).is_file()

    loaded = load_vector_store(store_dir, allowed_root=tmp_path)
    assert loaded.total_vectors == 1
    results = search_similar_chunks(loaded, embedder.embed_query("FAISS vector"), top_k=1)
    assert results[0].chunk.document_name == "saved.pdf"

    # Untrusted path outside allowed_root must be rejected
    outside_dir = tmp_path.parent / "outside_store"
    with pytest.raises(VectorStoreError, match="untrusted"):
        load_vector_store(outside_dir, allowed_root=tmp_path)

    # Tampered index file must fail SHA-256 verification
    (store_dir / INDEX_FILENAME).write_bytes(b"corrupted bytes")
    with pytest.raises(VectorStoreError, match="checksum"):
        load_vector_store(store_dir, allowed_root=tmp_path)


def test_document_manager_deduplication_removal_and_rebuild(tmp_path: Path) -> None:
    """Verify DocumentManager skips unchanged PDFs, rebuilds on removal, and persists."""
    import io

    embedder = EmbeddingService(model_loader=lambda _name: KeywordEmbedder())
    manager = DocumentManager(
        embedding_service=embedder,
        uploads_dir=tmp_path / "uploads",
        vector_store_dir=tmp_path / "vector_store",
        persist=True,
    )

    pdf_a = io.BytesIO(build_text_pdf(["FAISS vector indexing page one."]))
    pdf_a.name = "alpha.pdf"
    pdf_b = io.BytesIO(build_text_pdf(["Gemini LLM reasoning page one."]))
    pdf_b.name = "beta.pdf"

    first_run = manager.ingest_pdfs([pdf_a, pdf_b], chunk_size=500, chunk_overlap=100)
    assert first_run.added_documents == ["alpha.pdf", "beta.pdf"]
    assert manager.vector_store.total_vectors == 2

    # Re-ingesting identical alpha.pdf should skip without duplicating vectors
    pdf_a.seek(0)
    second_run = manager.ingest_pdfs([pdf_a], chunk_size=500, chunk_overlap=100)
    assert second_run.skipped_unchanged == ["alpha.pdf"]
    assert manager.vector_store.total_vectors == 2

    # Removing alpha.pdf should rebuild store with only beta.pdf remaining
    assert manager.remove_document("alpha.pdf") is True
    assert manager.vector_store.total_vectors == 1
    assert manager.vector_store.list_document_names() == ["beta.pdf"]

    # Rebuilding with custom chunk size succeeds
    rebuilt_count = manager.rebuild_index(chunk_size=300, chunk_overlap=50)
    assert rebuilt_count == 1


def test_document_manager_reloads_persisted_store_and_clears(tmp_path: Path) -> None:
    """Verify a fresh DocumentManager reconstructs document records from disk and clears cleanly."""
    import io

    embedder = EmbeddingService(model_loader=lambda _name: KeywordEmbedder())
    uploads_dir = tmp_path / "uploads"
    store_dir = tmp_path / "vector_store"

    manager_one = DocumentManager(
        embedding_service=embedder,
        uploads_dir=uploads_dir,
        vector_store_dir=store_dir,
        persist=True,
    )
    pdf = io.BytesIO(build_text_pdf(["Page one vector text.", "Page two FAISS search."]))
    pdf.name = "persisted.pdf"
    manager_one.ingest_pdfs([pdf])

    # Fresh manager simulates app restart
    manager_two = DocumentManager(
        embedding_service=embedder,
        uploads_dir=uploads_dir,
        vector_store_dir=store_dir,
        persist=True,
    )
    assert manager_two.load_persisted_store() is True
    assert manager_two.vector_store.total_vectors == 2
    docs = manager_two.list_documents()
    assert len(docs) == 1
    assert docs[0]["document_name"] == "persisted.pdf"
    assert docs[0]["extracted_pages"] == 2

    manager_two.clear_all()
    assert manager_two.vector_store.total_vectors == 0
    assert manager_two.list_documents() == []
    assert not (store_dir / INDEX_FILENAME).exists()
