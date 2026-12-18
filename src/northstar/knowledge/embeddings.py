"""Gemini embedding service with batching support."""

from __future__ import annotations

import hashlib
import logging
import math
import re

from google import genai
from google.genai import types

from northstar.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _generate_mock_embedding(text: str, dim: int = 768) -> list[float]:
    """Generate a deterministic feature-hashed embedding for offline testing.

    Uses signed random projection over word unigrams and bigrams so that
    texts sharing terms have positive cosine similarity.
    """
    vec = [0.0] * dim
    tokens = re.findall(r"\b\w+\b", text.lower()) or ["empty"]
    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingService:
    """Wraps Gemini ``text-embedding-004`` with automatic batching.

    Supports different *task types* so the same model produces
    optimised embeddings for documents vs. queries.
    Falls back to deterministic offline embeddings if no valid API key is present.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model = self._settings.embedding_model
        self._batch_size = self._settings.embedding_batch_size
        self._api_key = self._settings.google_api_key.strip()
        self._is_mock = (
            self._settings.use_mock_providers
            or not self._api_key
            or self._api_key == "your-api-key-here"
        )
        if self._is_mock:
            logger.info("EmbeddingService operating in mock/offline mode")
            self._client = None
        else:
            self._client = genai.Client(api_key=self._api_key)

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Embed a list of texts, batching automatically.

        Args:
            texts: Strings to embed.
            task_type: One of ``RETRIEVAL_DOCUMENT``, ``RETRIEVAL_QUERY``,
                ``SEMANTIC_SIMILARITY``, ``CLASSIFICATION``, ``CLUSTERING``.

        Returns:
            Parallel list of embedding vectors.
        """
        if self._is_mock:
            return [_generate_mock_embedding(t, self._settings.embedding_dimensions) for t in texts]

        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            logger.debug(
                "Embedding batch %d–%d of %d texts",
                i + 1,
                i + len(batch),
                len(texts),
            )
            result = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self._settings.embedding_dimensions,
                ),
            )
            all_embeddings.extend([e.values for e in result.embeddings])

        logger.info(
            "Embedded %d text(s) -> %d-dim vectors",
            len(texts),
            self._settings.embedding_dimensions,
        )
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query (uses ``RETRIEVAL_QUERY`` task type)."""
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
