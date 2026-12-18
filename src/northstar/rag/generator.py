"""LLM response generation with citation grounding using Gemini 2.5 Flash."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from northstar.config import Settings, get_settings
from northstar.models import RetrievalResult
from northstar.prompts.manager import default_prompt_manager
from northstar.rag.citations import Citation, CitationEngine

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at",
    "to", "for", "with", "by", "about", "what", "how", "many", "does", "do", "of",
}


@dataclass
class GenerationResult:
    """The outcome of a RAG generation."""

    answer: str
    citations: list[Citation]
    grounding_score: float
    is_grounded: bool
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Generator:
    """Generates answers with citation grounding using Gemini 2.5 Flash."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model = self._settings.llm_model
        self._citation_engine = CitationEngine()
        self._api_key = self._settings.google_api_key.strip()
        self._is_mock = (
            self._settings.use_mock_providers
            or not self._api_key
            or self._api_key == "your-api-key-here"
        )
        if not self._is_mock:
            self._client = genai.Client(api_key=self._api_key)
        else:
            self._client = None
            logger.info("Generator running in offline/extractive mode (no Gemini key)")

    def _fallback_generate(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> str:
        """Extractive fallback answer synthesis when no API key is provided."""
        if not results:
            return "I cannot find any relevant documents to answer your question."

        # Pick top relevant sentences/lines from candidate chunks
        query_words = set(re.findall(r"\b\w+\b", query.lower())) - _STOPWORDS
        if not query_words:
            query_words = set(re.findall(r"\b\w+\b", query.lower()))
        matched_sentences: list[tuple[str, int, int]] = []

        for idx, r in enumerate(results[:3], start=1):
            # Split on sentence-ending periods (not decimal numbers like 2499.99) or newlines
            raw_parts = re.split(r"(?<!\d)\.(?!\d)|\n+", r.chunk.content)
            sentences = [s.strip() for s in raw_parts if len(s.strip()) > 15]
            for s in sentences:
                s_tokens = set(re.findall(r"\b\w+\b", s.lower()))
                overlap = sum(1 for w in query_words if w in s_tokens)
                if overlap > 0:
                    matched_sentences.append((s, overlap, idx))

        matched_sentences.sort(key=lambda x: x[1], reverse=True)

        if matched_sentences:
            top_parts = []
            seen = set()
            for s, _, ref in matched_sentences[:3]:
                if s not in seen:
                    top_parts.append(f"{s} [{ref}]")
                    seen.add(s)
            return ". ".join(top_parts) + "."

        # Default fallback
        first_chunk = results[0].chunk.content.strip()[:200]
        return f'According to the documentation: "{first_chunk}..." [1]'

    def generate(
        self,
        query: str,
        results: list[RetrievalResult],
        conversation_history: list[dict] | None = None,
        temperature: float = 0.2,
    ) -> GenerationResult:
        """Generate a cited answer for the user query given retrieved context."""
        context_items = self._citation_engine.format_context_for_prompt(results)
        system_instruction = default_prompt_manager.render("system.j2")
        prompt = default_prompt_manager.render(
            "rag_answer.j2",
            query=query,
            context=context_items,
            conversation_history=conversation_history,
        )

        if self._is_mock or self._client is None:
            raw_answer = self._fallback_generate(query, results)
            grounding = self._citation_engine.extract_and_verify(raw_answer, results)
            return GenerationResult(
                answer=grounding.cleaned_answer,
                citations=grounding.citations,
                grounding_score=grounding.grounding_score,
                is_grounded=grounding.is_grounded,
                model="offline-extractive",
            )

        # Call Gemini with transient-error retry + extractive fallback
        response = None
        for attempt in range(2):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                break
            except genai_errors.APIError as exc:
                if attempt == 0 and exc.code in (429, 500, 503, 504):
                    logger.warning("Gemini transient error (%s), retrying...", exc.code)
                    time.sleep(1.0)
                    continue
                logger.warning("Gemini generation failed (%s); using extractive fallback", exc)
                raw_answer = self._fallback_generate(query, results)
                grounding = self._citation_engine.extract_and_verify(raw_answer, results)
                return GenerationResult(
                    answer=grounding.cleaned_answer,
                    citations=grounding.citations,
                    grounding_score=grounding.grounding_score,
                    is_grounded=grounding.is_grounded,
                    model=f"{self._model}-fallback",
                )

        raw_answer = response.text or "" if response else ""
        grounding = self._citation_engine.extract_and_verify(raw_answer, results)

        usage = response.usage_metadata if response else None
        prompt_tokens = usage.prompt_token_count if usage else 0
        completion_tokens = usage.candidates_token_count if usage else 0

        return GenerationResult(
            answer=grounding.cleaned_answer,
            citations=grounding.citations,
            grounding_score=grounding.grounding_score,
            is_grounded=grounding.is_grounded,
            model=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def generate_stream(
        self,
        query: str,
        results: list[RetrievalResult],
        conversation_history: list[dict] | None = None,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        """Stream chunks of the generated answer."""
        context_items = self._citation_engine.format_context_for_prompt(results)
        system_instruction = default_prompt_manager.render("system.j2")
        prompt = default_prompt_manager.render(
            "rag_answer.j2",
            query=query,
            context=context_items,
            conversation_history=conversation_history,
        )

        if self._is_mock or self._client is None:
            ans = self._fallback_generate(query, results)
            # Yield in word chunks
            for word in ans.split(" "):
                yield word + " "
            return

        # Streaming with Gemini (with graceful fallback on transient 503/429)
        try:
            response_stream = self._client.models.generate_content_stream(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            for chunk in response_stream:
                if chunk.text:
                    yield chunk.text
        except genai_errors.APIError as exc:
            logger.warning("Gemini stream failed (%s); falling back to extractive stream", exc)
            ans = self._fallback_generate(query, results)
            for word in ans.split(" "):
                yield word + " "
