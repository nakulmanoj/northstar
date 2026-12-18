"""Re-ranker for ordering candidate retrieval results."""

from __future__ import annotations

import logging
import re
from typing import Sequence

from northstar.models import RetrievalResult

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at",
    "to", "for", "with", "by", "about", "what", "how", "many", "does", "do", "of",
}


class ReRanker:
    """Scores candidate chunks against the user query for optimal precision.

    Attempts to use `sentence_transformers.CrossEncoder` if available.
    Otherwise gracefully falls back to an exact keyword + token overlap
    weighted ranking algorithm that boosts exact query term matches.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
            logger.info("Loaded CrossEncoder model: %s", self._model_name)
        except Exception:
            logger.info("CrossEncoder not loaded; using fast lexical-semantic blend re-ranker")
            self._model = None

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_n: int = 5,
    ) -> list[RetrievalResult]:
        """Re-rank candidates for the given query and return top_n."""
        if not candidates:
            return []

        if len(candidates) <= 1:
            return list(candidates[:top_n])

        if self._model is not None:
            pairs = [[query, c.chunk.content] for c in candidates]
            scores = self._model.predict(pairs)
            scored = list(zip(candidates, scores))
            scored.sort(key=lambda x: x[1], reverse=True)
            results = []
            for item, s in scored[:top_n]:
                # Normalized sigmoid approx
                norm_score = 1.0 / (1.0 + (2.71828 ** (-float(s))))
                item.score = round(norm_score, 4)
                results.append(item)
            return results

        # Fallback scoring: blend initial vector score with query token density
        query_words = set(re.findall(r"\b\w+\b", query.lower())) - _STOPWORDS
        if not query_words:
            query_words = set(re.findall(r"\b\w+\b", query.lower()))
        scored_candidates = []
        for c in candidates:
            content_tokens = set(re.findall(r"\b\w+\b", c.chunk.content.lower()))
            match_count = sum(1 for w in query_words if w in content_tokens)
            term_overlap = match_count / max(len(query_words), 1)

            # Combined score: 40% original retrieval score + 60% lexical overlap boost
            blended_score = (c.score * 0.4) + (term_overlap * 0.6)
            scored_candidates.append((c, blended_score))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        results = []
        for c, s in scored_candidates[:top_n]:
            c.score = round(s, 4)
            results.append(c)
        return results
