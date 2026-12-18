"""End-to-end ingestion pipeline: parse → chunk → embed → store."""

from __future__ import annotations

import logging
from pathlib import Path

from northstar.config import Settings, get_settings
from northstar.ingestion.chunker import Chunker
from northstar.ingestion.parsers import SUPPORTED_EXTENSIONS, parse
from northstar.knowledge.embeddings import EmbeddingService
from northstar.knowledge.metadata import MetadataStore
from northstar.knowledge.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class IngestPipeline:
    """Orchestrates document ingestion from file to indexed vector chunks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._chunker = Chunker(self._settings)
        self._embeddings = EmbeddingService(self._settings)
        self._vectorstore = VectorStore(self._settings)
        self._metadata = MetadataStore(self._settings)

    def ingest_file(self, file_path: str | Path) -> dict:
        """Ingest a single file end-to-end.

        Pipeline:  file → parse → chunk → embed → vector store → metadata

        Args:
            file_path: Path to the document file.

        Returns:
            Dict with ``document_id``, ``chunks_created``, ``status``.
        """
        file_path = Path(file_path)
        logger.info("▶ Ingesting %s", file_path.name)

        # 1 — Parse
        documents = parse(file_path)
        if not documents:
            logger.warning("No content extracted from %s", file_path.name)
            return {"document_id": None, "chunks_created": 0, "status": "empty"}

        # Use the first document's ID as the canonical doc_id for this file
        doc_id = documents[0].doc_id

        # Deduplicate: remove previously indexed chunks for the same source filename
        existing_ids = self._metadata.find_by_source(file_path.name)
        for old_id in existing_ids:
            self._vectorstore.delete_by_doc_id(old_id)
            self._metadata.delete_document(old_id)

        # 2 — Chunk
        chunks = self._chunker.chunk_documents(documents)
        if not chunks:
            return {"document_id": doc_id, "chunks_created": 0, "status": "no_chunks"}

        # 3 — Embed
        texts = [c.content for c in chunks]
        embeddings = self._embeddings.embed_texts(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb

        # 4 — Store vectors
        self._vectorstore.add_chunks(chunks)

        # 5 — Register metadata
        self._metadata.register_document(
            doc_id=doc_id,
            source=file_path.name,
            doc_type=documents[0].doc_type.value,
            chunk_count=len(chunks),
        )

        logger.info(
            "✔ Ingested %s → %d chunks (doc_id=%s)",
            file_path.name,
            len(chunks),
            doc_id[:8],
        )
        return {
            "document_id": doc_id,
            "chunks_created": len(chunks),
            "status": "indexed",
        }

    def ingest_directory(self, dir_path: str | Path) -> list[dict]:
        """Ingest every supported file in a directory (non-recursive).

        Returns:
            List of per-file result dicts.
        """
        dir_path = Path(dir_path)
        results: list[dict] = []

        for fp in sorted(dir_path.iterdir()):
            if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    results.append(self.ingest_file(fp))
                except Exception as exc:
                    logger.error("Failed to ingest %s: %s", fp.name, exc)
                    results.append(
                        {
                            "document_id": None,
                            "source": fp.name,
                            "chunks_created": 0,
                            "status": f"error: {exc}",
                        }
                    )

        logger.info("Directory ingest finished — %d file(s) processed", len(results))
        return results
