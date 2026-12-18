"""ChromaDB vector store abstraction."""

from __future__ import annotations

import logging

import chromadb

from northstar.config import Settings, get_settings
from northstar.models import Chunk, RetrievalResult

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-backed vector store for chunk storage and retrieval."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        persist_dir = self._settings.chroma_persist_dir
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self._settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection '%s' ready (%d chunks stored)",
            self._settings.chroma_collection_name,
            self._collection.count(),
        )

    # ── Write ─────────────────────────────────────────────

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add chunks with pre-computed embeddings to the store.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        embeddings = [c.embedding for c in chunks if c.embedding is not None]

        # Build ChromaDB-safe metadata (values must be str|int|float|bool)
        metadatas: list[dict] = []
        for c in chunks:
            safe: dict = {}
            for k, v in c.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    safe[k] = v
                else:
                    safe[k] = str(v)
            safe["doc_id"] = c.doc_id
            safe["chunk_index"] = c.chunk_index
            metadatas.append(safe)

        kwargs: dict = dict(ids=ids, documents=documents, metadatas=metadatas)
        if len(embeddings) == len(chunks):
            kwargs["embeddings"] = embeddings

        self._collection.add(**kwargs)
        logger.info("Added %d chunk(s) to vector store", len(chunks))
        return len(chunks)

    # ── Read ──────────────────────────────────────────────

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[RetrievalResult]:
        """Search for similar chunks by embedding vector.

        Args:
            query_embedding: The query embedding vector.
            top_k: Maximum results to return.
            where: Optional ChromaDB metadata filter.

        Returns:
            Ranked list of ``RetrievalResult``.
        """
        if self._collection.count() == 0:
            return []

        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self._collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        retrieval_results: list[RetrievalResult] = []
        for i in range(len(results["ids"][0])):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            chunk = Chunk(
                content=results["documents"][0][i],
                doc_id=metadata.get("doc_id", ""),
                metadata=metadata,
                chunk_id=results["ids"][0][i],
                chunk_index=metadata.get("chunk_index", 0),
            )
            # ChromaDB returns cosine distance — convert to similarity
            distance = results["distances"][0][i] if results["distances"] else 0.0
            score = 1.0 - distance

            retrieval_results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    source=metadata.get("source", ""),
                    page=metadata.get("page"),
                    section=metadata.get("section"),
                )
            )

        return retrieval_results

    # ── Delete / admin ────────────────────────────────────

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all chunks belonging to a document."""
        self._collection.delete(where={"doc_id": doc_id})
        logger.info("Deleted chunks for doc_id=%s", doc_id)

    def count(self) -> int:
        """Total number of chunks in the store."""
        return self._collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection (⚠ destructive)."""
        self._client.delete_collection(self._settings.chroma_collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Vector store reset — all data deleted")
