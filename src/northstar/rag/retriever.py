"""Hybrid retriever combining dense vector search and sparse BM25 retrieval."""

from __future__ import annotations

import logging
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from northstar.config import Settings, get_settings
from northstar.knowledge.embeddings import EmbeddingService
from northstar.knowledge.vectorstore import VectorStore
from northstar.models import Chunk, RetrievalResult
from northstar.rag.reranker import ReRanker

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines dense semantic search (ChromaDB) and lexical search (BM25)

    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._embeddings = EmbeddingService(self._settings)
        self._vectorstore = VectorStore(self._settings)
        self._reranker = ReRanker()

    def _get_all_chunks(self) -> list[Chunk]:
        """Fetch all chunks currently stored in vector store for BM25 indexing."""
        collection = self._vectorstore._collection
        count = collection.count()
        if count == 0:
            return []

        data = collection.get(include=["documents", "metadatas"])
        chunks: list[Chunk] = []
        for i in range(len(data["ids"])):
            meta = data["metadatas"][i] if data["metadatas"] else {}
            chunks.append(
                Chunk(
                    chunk_id=data["ids"][i],
                    content=data["documents"][i],
                    doc_id=meta.get("doc_id", ""),
                    metadata=meta,
                    chunk_index=meta.get("chunk_index", 0),
                )
            )
        return chunks

    def _bm25_search(
        self, query: str, chunks: list[Chunk], top_k: int = 10
    ) -> list[RetrievalResult]:
        """Run BM25 search over all chunks."""
        if not chunks:
            return []

        tokenized_corpus = [re.findall(r"\b\w+\b", c.content.lower()) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = re.findall(r"\b\w+\b", query.lower())
        scores = bm25.get_scores(tokenized_query)

        scored = list(zip(chunks, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results: list[RetrievalResult] = []
        max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0

        for chunk, score in scored[:top_k]:
            if score <= 0:
                continue
            meta = chunk.metadata
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=round(score / max_score, 4),  # normalized
                    source=meta.get("source", ""),
                    page=meta.get("page"),
                    section=meta.get("section"),
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        use_hybrid: bool = True,
        use_reranking: bool = True,
        extra_queries: list[str] | None = None,
    ) -> list[RetrievalResult]:
        """Execute hybrid retrieval with Reciprocal Rank Fusion and re-ranking.

        Args:
            query: User's primary search query.
            top_k: Number of final results.
            filters: Optional metadata filters for vector search.
            use_hybrid: Whether to combine dense vector and BM25 sparse search.
            use_reranking: Whether to apply cross-encoder re-ranking to candidates.
            extra_queries: Optional expanded queries from query rewriting.
        """
        top_k = top_k or self._settings.retrieval_top_k
        fetch_k = min(top_k * 2, 30)
        all_queries = [query] + [q for q in (extra_queries or []) if q and q != query]

        # 1. Dense Vector Search (across primary + expanded queries)
        rrf_constant = 60
        chunk_map: dict[str, RetrievalResult] = {}
        rrf_scores: dict[str, float] = defaultdict(float)

        dense_results: list[RetrievalResult] = []
        for q in all_queries:
            query_embedding = self._embeddings.embed_query(q)
            hits = self._vectorstore.search(
                query_embedding=query_embedding,
                top_k=fetch_k,
                where=filters,
            )
            if q == query:
                dense_results = hits
            for rank, item in enumerate(hits, start=1):
                cid = item.chunk.chunk_id
                if cid not in chunk_map:
                    chunk_map[cid] = item
                rrf_scores[cid] += 1.0 / (rrf_constant + rank)

        if not use_hybrid and len(all_queries) == 1:
            candidates = dense_results
        else:
            if use_hybrid:
                # 2. Sparse BM25 Search across primary + expanded queries
                all_chunks = self._get_all_chunks()
                if filters:
                    all_chunks = [
                        c for c in all_chunks
                        if all(c.metadata.get(k) == v for k, v in filters.items())
                    ]
                for q in all_queries:
                    sparse_results = self._bm25_search(q, all_chunks, top_k=fetch_k)
                    for rank, item in enumerate(sparse_results, start=1):
                        cid = item.chunk.chunk_id
                        if cid not in chunk_map:
                            chunk_map[cid] = item
                        rrf_scores[cid] += 1.0 / (rrf_constant + rank)

            # 3. Rank by combined RRF score
            sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
            candidates = []
            for cid, score in sorted_items[:fetch_k]:
                item = chunk_map[cid]
                item.score = score
                candidates.append(item)

        # 4. Re-ranking
        if use_reranking and candidates:
            final_results = self._reranker.rerank(query, candidates, top_n=top_k)
        else:
            final_results = candidates[:top_k]

        logger.info(
            "Hybrid retrieval returned %d chunks for query: %s",
            len(final_results),
            query[:60],
        )
        return final_results


# Retain alias for backward compatibility
Retriever = HybridRetriever
