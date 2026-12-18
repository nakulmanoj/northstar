"""Document chunking engine using recursive character splitting."""

from __future__ import annotations

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from northstar.config import Settings, get_settings
from northstar.models import Chunk, Document

logger = logging.getLogger(__name__)


class Chunker:
    """Splits documents into overlapping chunks for embedding.

    Uses LangChain's RecursiveCharacterTextSplitter with configurable
    chunk size and overlap.  Metadata from the source document is
    propagated to every chunk.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single document into chunks, preserving metadata."""
        texts = self._splitter.split_text(document.content)

        chunks: list[Chunk] = []
        for idx, text in enumerate(texts):
            chunk_metadata = {
                **document.metadata,
                "source": document.source,
                "doc_type": document.doc_type.value,
                "chunk_index": idx,
                "total_chunks": len(texts),
            }
            chunks.append(
                Chunk(
                    content=text,
                    doc_id=document.doc_id,
                    metadata=chunk_metadata,
                    chunk_index=idx,
                )
            )

        logger.debug(
            "Chunked document %s into %d chunks",
            document.doc_id[:8],
            len(chunks),
        )
        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Split multiple documents into chunks."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))

        logger.info(
            "Chunked %d document(s) into %d total chunks",
            len(documents),
            len(all_chunks),
        )
        return all_chunks
