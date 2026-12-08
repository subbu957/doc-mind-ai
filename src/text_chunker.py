"""Text chunking module using LangChain text splitters (Phase 3).

Splits page-level extracted PDF text into configurable overlapping chunks while
preserving source document filename, page number, and unique chunk IDs.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from config import settings

logger = logging.getLogger("documind.text_chunker")


class TextChunk(BaseModel):
    """Represents a single chunk of text with source citation metadata."""

    chunk_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str

    @property
    def filename(self) -> str:
        """Alias for `document_name` for compatibility."""
        return self.document_name

    def to_langchain_document(self) -> Document:
        """Convert this chunk into a LangChain Document with metadata."""
        return Document(
            page_content=self.text,
            metadata={
                "chunk_id": self.chunk_id,
                "document_name": self.document_name,
                "page_number": self.page_number,
                "chunk_index": self.chunk_index,
            },
        )


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    """Ensure chunk size and overlap settings are valid positive bounds."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")


def chunk_text_pages(
    pages: Sequence[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split extracted PDF page dictionaries into overlapping TextChunk objects.

    Args:
        pages: Sequence of page dicts with `document_name`, `page_number`, and `text`.
        chunk_size: Target maximum characters per chunk (default from config: 800).
        chunk_overlap: Overlap characters between adjacent chunks (default: 150).

    Returns:
        Ordered list of TextChunk instances preserving filename and page numbers.
    """
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    validate_chunk_settings(resolved_size, resolved_overlap)

    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[TextChunk] = []
    for page in pages:
        raw_text = str(page.get("text", "") or "").strip()
        if not raw_text:
            continue

        doc_name = str(page.get("document_name") or page.get("filename") or "document.pdf")
        page_number = int(page.get("page_number", 1))

        split_texts = splitter.split_text(raw_text)
        for idx, segment in enumerate(split_texts):
            cleaned_segment = segment.strip()
            if not cleaned_segment:
                continue
            chunk_id = f"{doc_name}::p{page_number}::c{idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_name=doc_name,
                    page_number=page_number,
                    chunk_index=idx,
                    text=cleaned_segment,
                )
            )

    logger.info(
        "Created %d chunks from %d page(s) (chunk_size=%d, overlap=%d).",
        len(chunks),
        len(pages),
        resolved_size,
        resolved_overlap,
    )
    return chunks


class TextChunker:
    """Configurable text splitter preserving document and page metadata."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )
        validate_chunk_settings(self.chunk_size, self.chunk_overlap)

    def chunk_pages(self, pages: Sequence[dict[str, Any]]) -> list[TextChunk]:
        """Split extracted PDF page dicts into TextChunk models."""
        return chunk_text_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def to_langchain_documents(self, chunks: Sequence[TextChunk]) -> list[Document]:
        """Convert TextChunk objects into LangChain Document instances."""
        return [chunk.to_langchain_document() for chunk in chunks]
