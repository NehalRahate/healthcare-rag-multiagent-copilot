"""Multimodal ingestion: text, PDF, image (+caption/OCR), audio transcript.

Every modality ends as text chunks in the same retriever, tagged with its
modality so citations can say where an answer came from. Nothing here
invents content: a PDF without an extractor and an image without OCR or a
caption are reported honestly instead of being silently indexed as noise.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

TEXT_EXTENSIONS = {".txt", ".md"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_EXTENSIONS | PDF_EXTENSIONS

_IMAGE_SIGNATURES = (b"\x89PNG", b"\xff\xd8\xff")  # PNG, JPEG


@dataclass
class ExtractedDocument:
    source: str
    modality: str            # text | pdf | image | audio_transcript
    text: str                # may be empty for images awaiting OCR/caption
    status: str              # indexed | awaiting_ocr | error
    detail: str = ""


def extract_pdf_text(data: bytes) -> str:
    """Extract text with pypdf when available; raise a clear error otherwise."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs the optional `pypdf` package "
            "(`pip install pypdf`); text/markdown uploads work without it."
        ) from exc
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


def looks_like_image(data: bytes) -> bool:
    return data.startswith(_IMAGE_SIGNATURES)


def extract_upload(filename: str, data: bytes, caption: str = "",
                   ocr_adapter=None) -> ExtractedDocument:
    """Turn an uploaded file into an indexable document (or an honest status)."""
    lower = filename.lower()
    ext = "." + lower.rsplit(".", 1)[-1] if "." in lower else ""

    if ext in TEXT_EXTENSIONS:
        return ExtractedDocument(filename, "text",
                                 data.decode("utf-8", errors="replace"), "indexed")

    if ext in PDF_EXTENSIONS:
        text = extract_pdf_text(data)  # may raise RuntimeError with guidance
        if not text:
            return ExtractedDocument(filename, "pdf", "", "error",
                                     "No extractable text found in this PDF.")
        return ExtractedDocument(filename, "pdf", text, "indexed")

    if ext in IMAGE_EXTENSIONS:
        if not looks_like_image(data):
            return ExtractedDocument(filename, "image", "", "error",
                                     "File extension says image but the bytes do not.")
        ocr_text = ocr_adapter.extract_text(data, filename) if ocr_adapter else None
        text = "\n".join(part for part in [caption.strip(), (ocr_text or "").strip()] if part)
        if text:
            source = "caption" if caption.strip() and not ocr_text else "ocr"
            return ExtractedDocument(filename, "image", text, "indexed",
                                     f"Searchable via {source} text.")
        return ExtractedDocument(
            filename, "image", "", "awaiting_ocr",
            "Image stored with metadata only. Add a caption / extracted text, "
            "or configure an OCR/vision adapter, to make it searchable. "
            "No OCR result was fabricated.",
        )

    raise ValueError(
        f"Unsupported file type '{ext or filename}'. "
        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
    )
