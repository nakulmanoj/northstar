"""Unit tests for the chunking engine."""

from northstar.ingestion.chunker import Chunker
from northstar.models import Document, DocumentType


def test_chunk_document_preserves_metadata():
    chunker = Chunker()
    doc = Document(
        content="Section 1. This is the first sentence. " * 30,
        source="handbook.pdf",
        doc_type=DocumentType.PDF,
        metadata={"author": "HR", "page": 1},
    )

    chunks = chunker.chunk_document(doc)
    assert len(chunks) > 1

    for idx, c in enumerate(chunks):
        assert c.doc_id == doc.doc_id
        assert c.chunk_index == idx
        assert c.metadata["source"] == "handbook.pdf"
        assert c.metadata["page"] == 1
        assert c.metadata["author"] == "HR"
