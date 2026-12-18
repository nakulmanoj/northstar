"""Unified document parser supporting PDF, DOCX, HTML, TXT, CSV, JSON, Markdown."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import pymupdf as fitz

from northstar.models import Document, DocumentType

logger = logging.getLogger(__name__)

# ── Extension → type mapping ─────────────────────────────
EXTENSION_MAP: dict[str, DocumentType] = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".html": DocumentType.HTML,
    ".htm": DocumentType.HTML,
    ".txt": DocumentType.TXT,
    ".csv": DocumentType.CSV,
    ".json": DocumentType.JSON,
    ".md": DocumentType.MARKDOWN,
}

SUPPORTED_EXTENSIONS = set(EXTENSION_MAP.keys())


def detect_type(file_path: Path) -> DocumentType:
    """Detect document type from file extension."""
    ext = file_path.suffix.lower()
    if ext not in EXTENSION_MAP:
        raise ValueError(
            f"Unsupported file type: {ext}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return EXTENSION_MAP[ext]


# ── Individual parsers ────────────────────────────────────


def parse_pdf(file_path: Path) -> list[Document]:
    """Parse PDF using PyMuPDF, extracting text per page."""
    documents: list[Document] = []
    doc = fitz.open(file_path)
    try:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                documents.append(
                    Document(
                        content=text,
                        doc_type=DocumentType.PDF,
                        source=file_path.name,
                        metadata={
                            "page": page_num,
                            "total_pages": len(doc),
                            "file_path": str(file_path),
                        },
                    )
                )
    finally:
        doc.close()
    return documents


def parse_docx(file_path: Path) -> list[Document]:
    """Parse DOCX using unstructured, falling back to stdlib OOXML extraction."""
    content = ""
    try:
        from unstructured.partition.docx import partition_docx

        elements = partition_docx(filename=str(file_path))
        content = "\n\n".join(str(el) for el in elements if str(el).strip())
    except Exception:
        import xml.etree.ElementTree as ET
        import zipfile

        with zipfile.ZipFile(file_path) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs = []
        for p in root.findall(".//w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            if texts:
                paragraphs.append("".join(texts))
        content = "\n\n".join(paragraphs)

    if not content.strip():
        return []
    return [
        Document(
            content=content,
            doc_type=DocumentType.DOCX,
            source=file_path.name,
            metadata={"file_path": str(file_path)},
        )
    ]


def parse_html(file_path: Path) -> list[Document]:
    """Parse HTML using unstructured, falling back to BeautifulSoup/html.parser."""
    content = ""
    try:
        from unstructured.partition.html import partition_html

        elements = partition_html(filename=str(file_path))
        content = "\n\n".join(str(el) for el in elements if str(el).strip())
    except Exception:
        raw_html = file_path.read_text(encoding="utf-8")
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(raw_html, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            content = "\n".join(
                line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
            )
        except Exception:
            import re

            content = re.sub(r"<[^>]+>", " ", raw_html).strip()

    if not content.strip():
        return []
    return [
        Document(
            content=content,
            doc_type=DocumentType.HTML,
            source=file_path.name,
            metadata={"file_path": str(file_path)},
        )
    ]


def parse_txt(file_path: Path) -> list[Document]:
    """Parse plain text file."""
    content = file_path.read_text(encoding="utf-8")
    if not content.strip():
        return []
    return [
        Document(
            content=content,
            doc_type=DocumentType.TXT,
            source=file_path.name,
            metadata={"file_path": str(file_path)},
        )
    ]


def parse_markdown(file_path: Path) -> list[Document]:
    """Parse markdown file (preserves structure as-is)."""
    content = file_path.read_text(encoding="utf-8")
    if not content.strip():
        return []
    return [
        Document(
            content=content,
            doc_type=DocumentType.MARKDOWN,
            source=file_path.name,
            metadata={"file_path": str(file_path)},
        )
    ]


def parse_csv(file_path: Path) -> list[Document]:
    """Parse CSV — each row becomes a document."""
    documents: list[Document] = []
    with open(file_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=1):
            text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
            if text.strip():
                documents.append(
                    Document(
                        content=text,
                        doc_type=DocumentType.CSV,
                        source=file_path.name,
                        metadata={
                            "row": row_num,
                            "file_path": str(file_path),
                        },
                    )
                )
    return documents


def parse_json(file_path: Path) -> list[Document]:
    """Parse JSON — handles both single objects and arrays."""
    content = file_path.read_text(encoding="utf-8")
    data = json.loads(content)

    documents: list[Document] = []
    items = data if isinstance(data, list) else [data]
    for idx, item in enumerate(items):
        text = json.dumps(item, indent=2, ensure_ascii=False)
        documents.append(
            Document(
                content=text,
                doc_type=DocumentType.JSON,
                source=file_path.name,
                metadata={"index": idx, "file_path": str(file_path)},
            )
        )
    return documents


# ── Dispatcher ────────────────────────────────────────────

_PARSERS: dict[DocumentType, callable] = {
    DocumentType.PDF: parse_pdf,
    DocumentType.DOCX: parse_docx,
    DocumentType.HTML: parse_html,
    DocumentType.TXT: parse_txt,
    DocumentType.MARKDOWN: parse_markdown,
    DocumentType.CSV: parse_csv,
    DocumentType.JSON: parse_json,
}


def parse(file_path: str | Path) -> list[Document]:
    """Parse a document file into a list of Document objects.

    Automatically detects the file type from its extension and
    dispatches to the appropriate parser.

    Args:
        file_path: Path to the file to parse.

    Returns:
        List of Document objects extracted from the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type is not supported.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    doc_type = detect_type(file_path)
    parser = _PARSERS[doc_type]

    logger.info("Parsing %s as %s", file_path.name, doc_type.value)
    documents = parser(file_path)
    logger.info("Extracted %d document(s) from %s", len(documents), file_path.name)

    return documents
