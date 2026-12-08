"""Document lifecycle and vector index synchronization manager (Phases 2–4).

Coordinates multi-PDF extraction, deduplication via SHA-256 file hashes,
configurable chunking, embedding generation, FAISS indexing, safe disk storage,
and clean document removal with index rebuilding.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import BaseModel, Field

from config import settings
from src.embeddings import EmbeddingService
from src.pdf_processor import (
    DocumentFailure,
    ProcessedDocumentInfo,
    extract_multiple_pdfs,
    sanitize_filename,
)
from src.text_chunker import TextChunk, chunk_text_pages
from src.vector_store import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    FAISSVectorStore,
    create_vector_store,
    load_vector_store,
    save_vector_store,
)

logger = logging.getLogger("documind.document_manager")


class IndexedDocumentRecord(BaseModel):
    """Metadata record for an indexed PDF document."""

    document_name: str
    file_hash: str
    total_pages: int
    extracted_pages: int
    character_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    pages: list[dict[str, Any]] = Field(default_factory=list)


class IngestionSummary(BaseModel):
    """Summary returned after processing and indexing uploaded PDFs."""

    added_documents: list[str] = Field(default_factory=list)
    updated_documents: list[str] = Field(default_factory=list)
    skipped_unchanged: list[str] = Field(default_factory=list)
    errors: list[DocumentFailure] = Field(default_factory=list)
    total_chunks_added: int = 0


class DocumentManager:
    """Manages uploaded PDFs, deduplicated indexing, and FAISS persistence."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
        uploads_dir: Path | None = None,
        vector_store_dir: Path | None = None,
        persist: bool = False,
        max_file_size_bytes: int | None = None,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or create_vector_store(
            embedding_model=self.embedding_service.model_name
        )
        self.uploads_dir = (uploads_dir or settings.uploads_dir).resolve()
        self.vector_store_dir = (vector_store_dir or settings.vector_store_dir).resolve()
        self.persist = persist
        self.max_file_size_bytes = (
            max_file_size_bytes
            if max_file_size_bytes is not None
            else settings.max_file_size_bytes
        )
        self.documents: dict[str, IndexedDocumentRecord] = {}

        if self.persist:
            self.uploads_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store_dir.mkdir(parents=True, exist_ok=True)

    def _safe_upload_path(self, filename: str) -> Path:
        safe_name = sanitize_filename(filename)
        candidate = (self.uploads_dir / safe_name).resolve()
        if self.uploads_dir not in candidate.parents:
            raise ValueError(f"Unsafe upload path rejected: {safe_name}")
        return candidate

    def _sync_persistence(self) -> None:
        if not self.persist:
            return
        if self.vector_store.total_vectors > 0:
            save_vector_store(
                self.vector_store,
                self.vector_store_dir,
                allowed_root=self.vector_store_dir,
            )
        else:
            for fname in (INDEX_FILENAME, METADATA_FILENAME):
                target = self.vector_store_dir / fname
                if target.exists():
                    target.unlink()

    def load_persisted_store(self) -> bool:
        """Load persisted vector store if available and restore document records."""
        index_path = self.vector_store_dir / INDEX_FILENAME
        meta_path = self.vector_store_dir / METADATA_FILENAME
        if not (index_path.is_file() and meta_path.is_file()):
            return False
        self.vector_store = load_vector_store(
            self.vector_store_dir,
            allowed_root=self.vector_store_dir,
        )
        grouped: dict[str, list[TextChunk]] = {}
        for chunk in self.vector_store.chunks:
            grouped.setdefault(chunk.document_name, []).append(chunk)

        self.documents.clear()
        for doc_name, doc_chunks in grouped.items():
            pages_map: dict[int, list[str]] = {}
            for chunk in doc_chunks:
                pages_map.setdefault(chunk.page_number, []).append(chunk.text)
            reconstructed_pages = [
                {
                    "document_name": doc_name,
                    "page_number": page_num,
                    "text": "\n".join(texts),
                }
                for page_num, texts in sorted(pages_map.items())
            ]
            self.documents[doc_name] = IndexedDocumentRecord(
                document_name=doc_name,
                file_hash=f"persisted::{doc_name}",
                total_pages=max(pages_map.keys()),
                extracted_pages=len(pages_map),
                character_count=sum(len(c.text) for c in doc_chunks),
                chunk_count=len(doc_chunks),
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                pages=reconstructed_pages,
            )
        return True

    def clear_all(self) -> None:
        """Remove all loaded documents and reset the FAISS vector store."""
        self.documents.clear()
        self.vector_store = create_vector_store(
            embedding_model=self.embedding_service.model_name
        )
        self._sync_persistence()

    def ingest_pdfs(
        self,
        files: list[bytes | bytearray | BinaryIO | Path | str],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionSummary:
        """Extract, chunk, embed, and index uploaded PDFs with deduplication."""
        resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
        resolved_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )

        batch = extract_multiple_pdfs(files, max_size_bytes=self.max_file_size_bytes)
        summary = IngestionSummary(errors=batch.errors)

        for doc in batch.documents:
            existing = self.documents.get(doc.document_name)
            if (
                existing is not None
                and existing.file_hash == doc.file_hash
                and existing.chunk_size == resolved_size
                and existing.chunk_overlap == resolved_overlap
            ):
                summary.skipped_unchanged.append(doc.document_name)
                logger.info("Skipping unchanged PDF '%s'.", doc.document_name)
                continue

            chunks = chunk_text_pages(
                doc.pages,
                chunk_size=resolved_size,
                chunk_overlap=resolved_overlap,
            )
            if not chunks:
                summary.errors.append(
                    DocumentFailure(
                        document_name=doc.document_name,
                        error=f"No text chunks produced from '{doc.document_name}'.",
                    )
                )
                continue

            embeddings = self.embedding_service.embed_chunks(chunks)

            if existing is not None:
                self.vector_store.remove_document(doc.document_name)
                summary.updated_documents.append(doc.document_name)
            else:
                summary.added_documents.append(doc.document_name)

            self.vector_store.add_documents(chunks, embeddings)
            summary.total_chunks_added += len(chunks)

            self.documents[doc.document_name] = IndexedDocumentRecord(
                document_name=doc.document_name,
                file_hash=doc.file_hash,
                total_pages=doc.total_pages,
                extracted_pages=doc.extracted_pages,
                character_count=doc.character_count,
                chunk_count=len(chunks),
                chunk_size=resolved_size,
                chunk_overlap=resolved_overlap,
                pages=doc.pages,
            )

        if summary.added_documents or summary.updated_documents:
            self._sync_persistence()

        return summary

    def add_extracted_document(
        self,
        doc: ProcessedDocumentInfo,
        chunks: list[TextChunk],
    ) -> None:
        """Index pre-extracted document pages and chunks directly."""
        if doc.document_name in self.documents:
            self.vector_store.remove_document(doc.document_name)
        embeddings = self.embedding_service.embed_chunks(chunks)
        self.vector_store.add_documents(chunks, embeddings)
        self.documents[doc.document_name] = IndexedDocumentRecord(
            document_name=doc.document_name,
            file_hash=doc.file_hash,
            total_pages=doc.total_pages,
            extracted_pages=doc.extracted_pages,
            character_count=doc.character_count,
            chunk_count=len(chunks),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            pages=doc.pages,
        )
        self._sync_persistence()

    def remove_document(self, document_name: str) -> bool:
        """Remove a document from the registry and rebuild the FAISS index."""
        existed = document_name in self.documents
        self.documents.pop(document_name, None)
        removed_chunks = self.vector_store.remove_document(document_name)

        if self.persist:
            upload_path = self._safe_upload_path(document_name)
            if upload_path.exists():
                upload_path.unlink()
            self._sync_persistence()

        return existed or removed_chunks > 0

    def rebuild_index(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> int:
        """Rebuild the entire FAISS index for all currently loaded documents."""
        resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
        resolved_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )

        new_store = create_vector_store(embedding_model=self.embedding_service.model_name)
        total_chunks = 0

        for doc_name, record in self.documents.items():
            chunks = chunk_text_pages(
                record.pages,
                chunk_size=resolved_size,
                chunk_overlap=resolved_overlap,
            )
            if not chunks:
                continue
            embeddings = self.embedding_service.embed_chunks(chunks)
            new_store.add_documents(chunks, embeddings)
            total_chunks += len(chunks)
            self.documents[doc_name] = record.model_copy(
                update={
                    "chunk_count": len(chunks),
                    "chunk_size": resolved_size,
                    "chunk_overlap": resolved_overlap,
                }
            )

        self.vector_store = new_store
        self._sync_persistence()
        return total_chunks

    def list_documents(self) -> list[dict[str, Any]]:
        """Return lightweight document summaries for UI display."""
        return [
            {
                "document_name": record.document_name,
                "total_pages": record.total_pages,
                "extracted_pages": record.extracted_pages,
                "character_count": record.character_count,
                "chunk_count": record.chunk_count,
            }
            for record in self.documents.values()
        ]
