"""Query processing, rewriting, and decomposition."""

from __future__ import annotations

import json
import logging
import re

from google import genai
from google.genai import types

from northstar.config import Settings, get_settings
from northstar.prompts.manager import default_prompt_manager

logger = logging.getLogger(__name__)


class QueryRewriter:
    """Enhances raw user queries for optimal vector and lexical retrieval."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._api_key = self._settings.google_api_key.strip()
        self._is_mock = (
            self._settings.use_mock_providers
            or not self._api_key
            or self._api_key == "your-api-key-here"
        )
        self._client = None if self._is_mock else genai.Client(api_key=self._api_key)

    def rewrite(self, query: str, conversation_history: list[dict] | None = None) -> list[str]:
        """Rewrite input query into optimal search queries.

        Uses the ``query_rewrite.j2`` prompt template with Gemini when an API key
        is configured, and falls back to deterministic rule-based expansion offline.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        if self._client is not None:
            try:
                prompt = default_prompt_manager.render(
                    "query_rewrite.j2",
                    query=clean_query,
                    conversation_history=conversation_history,
                )
                response = self._client.models.generate_content(
                    model=self._settings.llm_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                text = (response.text or "").strip()
                # Strip optional markdown code fences
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
                payload = json.loads(text)
                queries: list[str] = []
                optimized = payload.get("optimized_query")
                if isinstance(optimized, str) and optimized.strip():
                    queries.append(optimized.strip())
                for term in payload.get("search_terms", []):
                    if isinstance(term, str) and term.strip() and term.strip() not in queries:
                        queries.append(term.strip())
                if clean_query not in queries:
                    queries.append(clean_query)
                if queries:
                    return queries
            except Exception as exc:
                logger.warning("LLM query rewrite failed, using fallback: %s", exc)

        # Deterministic offline expansion: strip conversational prefixes
        normalized = re.sub(
            r"^(please\s+)?(tell\s+me\s+about|what\s+is|what\s+are|"
            r"how\s+much\s+does|how\s+much\s+is|how\s+many|how\s+do\s+i|"
            r"can\s+you\s+explain)\s+",
            "",
            clean_query,
            flags=re.IGNORECASE,
        ).rstrip("?.").strip()

        queries = [clean_query]
        if normalized and normalized.lower() != clean_query.lower():
            queries.append(normalized)

        # Extract potential acronyms or capitalized phrases
        acronyms = re.findall(r"\b[A-Z]{2,}\b", clean_query)
        for acr in acronyms:
            if acr not in queries:
                queries.append(acr)

        return queries
