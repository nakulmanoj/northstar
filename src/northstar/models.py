"""Shared data models used across all NorthStar modules."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class DocumentType(str, Enum):
    """Supported document formats."""

    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    TXT = "txt"
    CSV = "csv"
    JSON = "json"
    MARKDOWN = "markdown"


@dataclass
class Document:
    """A parsed document (or page) before chunking."""

    content: str
    metadata: dict = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    doc_type: DocumentType = DocumentType.TXT
    source: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class Chunk:
    """A text chunk ready for embedding and storage."""

    content: str
    doc_id: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    chunk_index: int = 0
    embedding: list[float] | None = None


@dataclass
class RetrievalResult:
    """A single retrieval hit with score and provenance."""

    chunk: Chunk
    score: float
    source: str = ""
    page: int | None = None
    section: str | None = None
