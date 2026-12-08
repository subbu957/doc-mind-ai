"""PDF validation and page-level text extraction module (Phase 2).

Provides reusable helpers to validate uploaded PDF files, safely sanitize
filenames, extract cleaned text page by page using PyPDF, and detect empty,
corrupted, encrypted, or scanned image-only PDF documents.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import settings

logger = logging.getLogger("documind.pdf_processor")

PDF_MAGIC_BYTES = b"%PDF-"


class PDFProcessingError(Exception):
    """Raised when a PDF file fails validation or cannot be processed."""


class PDFValidationResult(BaseModel):
    """Result of validating an uploaded or local PDF input."""

    is_valid: bool
    filename: str
    size_bytes: int = 0
    error: str | None = None


class ProcessedDocumentInfo(BaseModel):
    """Metadata summary for a single successfully extracted PDF."""

    document_name: str
    file_hash: str
    total_pages: int
    extracted_pages: int
    character_count: int
    pages: list[dict[str, Any]] = Field(default_factory=list)


class DocumentFailure(BaseModel):
    """Error entry for a file that failed validation or extraction in a batch."""

    document_name: str
    error: str


class BatchExtractionResult(BaseModel):
    """Combined output from processing one or more PDF files."""

    pages: list[dict[str, Any]] = Field(default_factory=list)
    documents: list[ProcessedDocumentInfo] = Field(default_factory=list)
    errors: list[DocumentFailure] = Field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from a filename."""
    base_name = Path(filename or "document.pdf").name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base_name)
    return cleaned or "document.pdf"


def compute_bytes_hash(raw_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 hash for file deduplication."""
    return hashlib.sha256(raw_bytes).hexdigest()


def _read_input_bytes(
    file_input: bytes | bytearray | BinaryIO | Path | str,
    filename: str | None = None,
) -> tuple[bytes, str]:
    """Read raw bytes and resolve a safe display filename from any supported input."""
    if isinstance(file_input, (bytes, bytearray)):
        raw_bytes = bytes(file_input)
        resolved_name = sanitize_filename(filename or "uploaded.pdf")
        return raw_bytes, resolved_name

    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.exists() or not path.is_file():
            raise PDFProcessingError(f"PDF file not found: {path.name}")
        resolved_name = sanitize_filename(filename or path.name)
        return path.read_bytes(), resolved_name

    if hasattr(file_input, "read"):
        raw_name = getattr(file_input, "name", None) or filename or "uploaded.pdf"
        resolved_name = sanitize_filename(str(raw_name))
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        raw_bytes = file_input.read()
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise PDFProcessingError(f"Expected binary stream for '{resolved_name}'.")
        return bytes(raw_bytes), resolved_name

    raise PDFProcessingError("Unsupported PDF input type.")


def clean_extracted_text(text: str) -> str:
    """Normalize line endings and whitespace while keeping paragraph breaks."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def validate_pdf(
    file_input: bytes | bytearray | BinaryIO | Path | str,
    filename: str | None = None,
    max_size_bytes: int | None = None,
) -> PDFValidationResult:
    """Validate file extension, size limits, and PDF header signature.

    Args:
        file_input: Uploaded file stream, raw PDF bytes, or filesystem path.
        filename: Optional explicit filename override.
        max_size_bytes: Maximum allowed size in bytes; defaults to configured limit.

    Returns:
        PDFValidationResult describing validity and any validation error message.
    """
    limit = max_size_bytes if max_size_bytes is not None else settings.max_file_size_bytes
    fallback_name = sanitize_filename(
        filename or getattr(file_input, "name", None) or (
            Path(file_input).name if isinstance(file_input, (str, Path)) else "uploaded.pdf"
        )
    )

    try:
        raw_bytes, resolved_name = _read_input_bytes(file_input, filename=fallback_name)
    except PDFProcessingError as exc:
        return PDFValidationResult(is_valid=False, filename=fallback_name, error=str(exc))

    size_bytes = len(raw_bytes)
    if Path(resolved_name).suffix.lower() != ".pdf":
        return PDFValidationResult(
            is_valid=False,
            filename=resolved_name,
            size_bytes=size_bytes,
            error=f"Invalid file type for '{resolved_name}'. Only .pdf files are supported.",
        )

    if size_bytes == 0:
        return PDFValidationResult(
            is_valid=False,
            filename=resolved_name,
            size_bytes=0,
            error=f"The uploaded file '{resolved_name}' is empty (0 bytes).",
        )

    if size_bytes > limit:
        max_mb = round(limit / (1024 * 1024), 2)
        return PDFValidationResult(
            is_valid=False,
            filename=resolved_name,
            size_bytes=size_bytes,
            error=(
                f"'{resolved_name}' exceeds the maximum allowed file size of {max_mb} MB."
            ),
        )

    header_window = raw_bytes[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
    if not header_window.startswith(PDF_MAGIC_BYTES):
        return PDFValidationResult(
            is_valid=False,
            filename=resolved_name,
            size_bytes=size_bytes,
            error=(
                f"'{resolved_name}' is not a valid PDF file (missing %PDF header)."
            ),
        )

    return PDFValidationResult(
        is_valid=True,
        filename=resolved_name,
        size_bytes=size_bytes,
    )


def _page_has_images(page: Any) -> bool:
    """Safely check whether a PyPDF page contains embedded raster images."""
    try:
        if getattr(page, "images", None):
            return len(page.images) > 0
    except (PdfReadError, KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        logger.debug("Unable to inspect page.images: %s", exc)

    try:
        resources = page.get("/Resources")
        if resources and "/XObject" in resources:
            xobjects = resources["/XObject"].get_object()
            for obj in xobjects.values():
                resolved = obj.get_object()
                if resolved.get("/Subtype") == "/Image":
                    return True
    except (PdfReadError, KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        logger.debug("Unable to inspect page XObject resources: %s", exc)
    return False


def extract_pdf_text(
    file_input: bytes | bytearray | BinaryIO | Path | str,
    filename: str | None = None,
    max_size_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Validate a PDF and extract cleaned text page-by-page with metadata.

    Each returned item has the structure:
        {
            "document_name": "example.pdf",
            "page_number": 1,
            "text": "Extracted page content",
        }
    """
    validation = validate_pdf(file_input, filename=filename, max_size_bytes=max_size_bytes)
    if not validation.is_valid:
        raise PDFProcessingError(validation.error or "Invalid PDF file.")

    raw_bytes, resolved_name = _read_input_bytes(file_input, filename=validation.filename)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    except PdfReadError as exc:
        logger.warning("Corrupted PDF '%s': %s", resolved_name, exc)
        raise PDFProcessingError(
            f"Could not read '{resolved_name}'. The PDF appears to be corrupted."
        ) from exc
    except Exception as exc:
        logger.warning("Unexpected error opening PDF '%s': %s", resolved_name, exc)
        raise PDFProcessingError(
            f"Failed to open '{resolved_name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
        except Exception as exc:
            raise PDFProcessingError(
                f"'{resolved_name}' is password-protected and cannot be read."
            ) from exc
        if decrypt_status == 0:
            raise PDFProcessingError(
                f"'{resolved_name}' is password-protected and cannot be read."
            )

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PDFProcessingError(
            f"Could not read pages from '{resolved_name}'. The PDF may be corrupted."
        ) from exc

    if total_pages == 0:
        raise PDFProcessingError(
            f"The PDF '{resolved_name}' has 0 pages and no content to extract."
        )

    extracted_pages: list[dict[str, Any]] = []
    has_embedded_images = False

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_page_text = page.extract_text() or ""
        except (PdfReadError, KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
            logger.warning(
                "Text extraction failed on %s page %d: %s",
                resolved_name,
                page_index,
                exc,
            )
            raw_page_text = ""

        cleaned_text = clean_extracted_text(raw_page_text)
        if cleaned_text:
            extracted_pages.append(
                {
                    "document_name": resolved_name,
                    "page_number": page_index,
                    "text": cleaned_text,
                }
            )
        elif _page_has_images(page):
            has_embedded_images = True

    if not extracted_pages:
        if has_embedded_images:
            raise PDFProcessingError(
                f"No selectable text was found in '{resolved_name}'. This looks like a "
                "scanned or image-based PDF, which requires OCR (Optical Character "
                "Recognition) before text can be extracted."
            )
        raise PDFProcessingError(
            f"The PDF '{resolved_name}' contains no extractable text (empty document)."
        )

    logger.info(
        "Extracted %d/%d pages from '%s'.",
        len(extracted_pages),
        total_pages,
        resolved_name,
    )
    return extracted_pages


def extract_multiple_pdfs(
    files: list[bytes | bytearray | BinaryIO | Path | str],
    max_size_bytes: int | None = None,
) -> BatchExtractionResult:
    """Extract text from multiple PDF inputs, collecting per-file successes and errors."""
    result = BatchExtractionResult()

    for file_item in files:
        display_name = sanitize_filename(
            getattr(file_item, "name", None)
            or (Path(file_item).name if isinstance(file_item, (str, Path)) else "uploaded.pdf")
        )
        try:
            raw_bytes, resolved_name = _read_input_bytes(file_item, filename=display_name)
            pages = extract_pdf_text(
                raw_bytes,
                filename=resolved_name,
                max_size_bytes=max_size_bytes,
            )
            reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
            total_chars = sum(len(p["text"]) for p in pages)
            doc_info = ProcessedDocumentInfo(
                document_name=resolved_name,
                file_hash=compute_bytes_hash(raw_bytes),
                total_pages=len(reader.pages),
                extracted_pages=len(pages),
                character_count=total_chars,
                pages=pages,
            )
            result.documents.append(doc_info)
            result.pages.extend(pages)
        except PDFProcessingError as exc:
            logger.warning("Skipping '%s': %s", display_name, exc)
            result.errors.append(DocumentFailure(document_name=display_name, error=str(exc)))
        except Exception as exc:
            logger.exception("Unexpected error processing '%s'", display_name)
            result.errors.append(
                DocumentFailure(
                    document_name=display_name,
                    error=f"Unexpected processing error for '{display_name}': {exc}",
                )
            )

    return result


class PDFProcessor:
    """Object-oriented facade over the PDF validation and extraction helpers."""

    def __init__(self, max_size_bytes: int | None = None) -> None:
        self.max_size_bytes = (
            max_size_bytes if max_size_bytes is not None else settings.max_file_size_bytes
        )

    def validate(
        self,
        file_input: bytes | bytearray | BinaryIO | Path | str,
        filename: str | None = None,
    ) -> PDFValidationResult:
        """Validate a single PDF file."""
        return validate_pdf(
            file_input,
            filename=filename,
            max_size_bytes=self.max_size_bytes,
        )

    def extract_text(
        self,
        file_input: bytes | bytearray | BinaryIO | Path | str,
        filename: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract cleaned page-level text dictionaries from a PDF file."""
        return extract_pdf_text(
            file_input,
            filename=filename,
            max_size_bytes=self.max_size_bytes,
        )

    def extract_many(
        self,
        files: list[bytes | bytearray | BinaryIO | Path | str],
    ) -> BatchExtractionResult:
        """Extract text from multiple PDF files while isolating per-file errors."""
        return extract_multiple_pdfs(files, max_size_bytes=self.max_size_bytes)
