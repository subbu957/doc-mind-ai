"""Phase 2 tests for PDF validation and text extraction (`src/pdf_processor.py`)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from src.pdf_processor import (
    PDFProcessingError,
    PDFProcessor,
    extract_multiple_pdfs,
    extract_pdf_text,
    sanitize_filename,
    validate_pdf,
)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_text_pdf(pages_text: list[str]) -> bytes:
    """Build a valid multi-page PDF 1.4 byte stream containing selectable text."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font (Helvetica)
    page_count = len(pages_text)
    page_obj_ids = [4 + i * 2 for i in range(page_count)]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {page_count} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, text in enumerate(pages_text):
        page_id = 4 + idx * 2
        content_id = page_id + 1
        stream_str = f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(text)}) Tj ET"
        stream_bytes = stream_str.encode("latin-1")

        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode(
                "ascii"
            )
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buffer.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("ascii"))

    buffer.write(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return buffer.getvalue()


def build_blank_pdf(num_pages: int = 1) -> bytes:
    """Build a valid PDF with blank pages and no text or images."""
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def build_scanned_image_pdf() -> bytes:
    """Build a PDF containing an embedded image XObject and zero selectable text."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    img_stream = DecodedStreamObject()
    img_stream.set_data(b"\xff")
    img_stream.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(1),
            NameObject("/Height"): NumberObject(1),
            NameObject("/ColorSpace"): NameObject("/DeviceGray"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
    )
    img_ref = writer._add_object(img_stream)

    xobjects = DictionaryObject({NameObject("/Im1"): img_ref})
    resources = DictionaryObject({NameObject("/XObject"): xobjects})
    page[NameObject("/Resources")] = resources

    content = DecodedStreamObject()
    content.set_data(b"q 100 0 0 100 72 600 cm /Im1 Do Q")
    page[NameObject("/Contents")] = writer._add_object(content)

    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_validate_pdf_accepts_valid_and_rejects_invalid_inputs() -> None:
    """Verify extension, size limit, empty bytes, and %PDF magic header checks."""
    valid_bytes = build_text_pdf(["Hello DocuMind AI"])
    ok_res = validate_pdf(valid_bytes, filename="sample.pdf")
    assert ok_res.is_valid is True
    assert ok_res.filename == "sample.pdf"
    assert ok_res.error is None

    bad_ext = validate_pdf(valid_bytes, filename="notes.txt")
    assert bad_ext.is_valid is False
    assert "Only .pdf" in (bad_ext.error or "")

    empty_file = validate_pdf(b"", filename="empty.pdf")
    assert empty_file.is_valid is False
    assert "empty" in (empty_file.error or "").lower()

    oversized = validate_pdf(valid_bytes, filename="big.pdf", max_size_bytes=10)
    assert oversized.is_valid is False
    assert "exceeds" in (oversized.error or "").lower()

    fake_pdf = validate_pdf(b"Not actually a PDF", filename="fake.pdf")
    assert fake_pdf.is_valid is False
    assert "%PDF" in (fake_pdf.error or "")


def test_sanitize_filename_prevents_path_traversal() -> None:
    """Verify directory segments and unsafe characters are stripped from filenames."""
    assert sanitize_filename("../../secret/../../report?.pdf") == "report_.pdf"
    assert sanitize_filename("C:\\Users\\test\\doc.pdf") == "doc.pdf"


def test_extract_pdf_text_preserves_pages_and_metadata(tmp_path: Path) -> None:
    """Extract multi-page PDF text and verify document_name, page_number, and text."""
    pdf_bytes = build_text_pdf(
        [
            "Page one introduces Retrieval Augmented Generation.",
            "Page two covers FAISS vector similarity search.",
        ]
    )
    pdf_file = tmp_path / "rag_guide.pdf"
    pdf_file.write_bytes(pdf_bytes)

    pages = extract_pdf_text(pdf_file)
    assert len(pages) == 2
    assert pages[0]["document_name"] == "rag_guide.pdf"
    assert pages[0]["page_number"] == 1
    assert "Retrieval Augmented Generation" in pages[0]["text"]
    assert pages[1]["document_name"] == "rag_guide.pdf"
    assert pages[1]["page_number"] == 2
    assert "FAISS vector similarity search" in pages[1]["text"]


def test_extract_pdf_text_handles_empty_corrupted_and_scanned_pdfs() -> None:
    """Verify clear, specific error messages for empty, corrupted, and scanned PDFs."""
    blank_pdf = build_blank_pdf(num_pages=2)
    with pytest.raises(PDFProcessingError, match="no extractable text"):
        extract_pdf_text(blank_pdf, filename="blank.pdf")

    corrupted_pdf = b"%PDF-1.4\n1 0 obj\n<< /broken"
    with pytest.raises(PDFProcessingError, match="corrupted"):
        extract_pdf_text(corrupted_pdf, filename="broken.pdf")

    scanned_pdf = build_scanned_image_pdf()
    with pytest.raises(PDFProcessingError, match="OCR"):
        extract_pdf_text(scanned_pdf, filename="scanned.pdf")


def test_extract_multiple_pdfs_isolates_failures() -> None:
    """Valid PDFs in a batch still succeed when another PDF in the batch fails."""
    good_stream = io.BytesIO(build_text_pdf(["First PDF content"]))
    good_stream.name = "good.pdf"

    bad_stream = io.BytesIO(build_scanned_image_pdf())
    bad_stream.name = "scan.pdf"

    batch = extract_multiple_pdfs([good_stream, bad_stream])
    assert len(batch.documents) == 1
    assert batch.documents[0].document_name == "good.pdf"
    assert len(batch.pages) == 1
    assert len(batch.errors) == 1
    assert batch.errors[0].document_name == "scan.pdf"
    assert "OCR" in batch.errors[0].error


def test_pdf_processor_facade_works() -> None:
    """Verify PDFProcessor class delegates properly to validation and extraction."""
    processor = PDFProcessor()
    stream = io.BytesIO(build_text_pdf(["Facade test page"]))
    stream.name = "facade.pdf"

    assert processor.validate(stream).is_valid is True
    pages = processor.extract_text(stream)
    assert len(pages) == 1
    assert pages[0]["text"] == "Facade test page"
