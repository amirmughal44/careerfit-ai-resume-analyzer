"""Resume file parsing helpers for PDF and DOCX uploads."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from docx import Document
from PyPDF2 import PdfReader


def _read_bytes(file_obj: BinaryIO | BytesIO) -> bytes:
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    data = file_obj.read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    return data


def extract_text_from_pdf(file_obj: BinaryIO | BytesIO) -> str:
    """Extract text from a readable PDF file."""

    try:
        reader = PdfReader(file_obj)
        pages_text = []
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
        return "\n".join(pages_text).strip()
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc


def extract_text_from_docx(file_obj: BinaryIO | BytesIO) -> str:
    """Extract paragraphs and table text from a DOCX file."""

    try:
        data = _read_bytes(file_obj)
        document = Document(BytesIO(data))
        parts = [paragraph.text for paragraph in document.paragraphs]

        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text:
                        parts.append(cell.text)

        return "\n".join(part for part in parts if part).strip()
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file: {exc}") from exc


def extract_resume_text(uploaded_file: BinaryIO | BytesIO, filename: str | None = None) -> str:
    """Detect file type and extract resume text."""

    name = filename or getattr(uploaded_file, "name", "")
    extension = Path(name).suffix.lower()

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if extension == ".pdf":
        return extract_text_from_pdf(uploaded_file)
    if extension == ".docx":
        return extract_text_from_docx(uploaded_file)

    raise ValueError("Unsupported file type. Please upload a PDF or DOCX resume.")
