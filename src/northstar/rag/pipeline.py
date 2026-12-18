"""Orchestrated RAG Pipeline with safety, hybrid retrieval, generation, and grounding."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator

from northstar.config import Settings, get_settings
from northstar.guardrails.input_guard import InputGuard
from northstar.guardrails.output_guard import OutputGuard
from northstar.observability.tracing import default_tracer
from northstar.rag.citations import Citation
from northstar.rag.generator import Generator
from northstar.rag.query import QueryRewriter
from northstar.rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass
class ChatResponse:
    """The complete response from the RAG pipeline."""

    answer: str
    citations: list[Citation]
    grounding_score: float
    retrieval_count: int
    latency_ms: int
    trace_id: str
    model: str
    is_safe: bool = True
    guardrail_warnings: list[str] = field(default_factory=list)


class RAGPipeline:
    """Enterprise RAG pipeline orchestrator."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._input_guard = InputGuard()
        self._output_guard = OutputGuard()
        self._query_rewriter = QueryRewriter(self._settings)
        self._retriever = HybridRetriever(self._settings)
        self._generator = Generator(self._settings)

    def answer(
        self,
        query: str,
        conversation_history: list[dict] | None = None,
        filters: dict | None = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        mask_pii: bool = True,
        conversation_id: str | None = None,
    ) -> ChatResponse:
        """Execute end-to-end question answering with guardrails, tracing, and citations."""
        start_time = time.perf_counter()
        trace_id = str(uuid.uuid4())
        logger.info("[trace_id=%s] Starting RAG execution for query: %s", trace_id, query[:60])

        # 1. Input Guardrails
        with default_tracer.span(
            "guardrails.input",
            trace_id=trace_id,
            attributes={"mask_pii": mask_pii, "conversation_id": conversation_id or ""},
        ) as span:
            self._input_guard.mask_pii = mask_pii
            input_check = self._input_guard.check(query)
            span.attributes["is_safe"] = input_check.is_safe
            span.attributes["pii_detected"] = input_check.pii_detected

        if not input_check.is_safe:
            latency = int((time.perf_counter() - start_time) * 1000)
            logger.warning("[trace_id=%s] Input blocked: %s", trace_id, input_check.reasons)
            return ChatResponse(
                answer="Your request could not be processed due to safety policy violations.",
                citations=[],
                grounding_score=0.0,
                retrieval_count=0,
                latency_ms=latency,
                trace_id=trace_id,
                model="guardrail",
                is_safe=False,
                guardrail_warnings=input_check.reasons,
            )

        sanitized_query = input_check.sanitized_query

        # 2. Query Rewriting & Expansion
        with default_tracer.span("rag.query_rewrite", trace_id=trace_id) as span:
            search_queries = self._query_rewriter.rewrite(
                sanitized_query, conversation_history=conversation_history
            )
            span.attributes["query_count"] = len(search_queries)

        # 3. Hybrid Retrieval (with expanded query fusion)
        primary_query = search_queries[0] if search_queries else sanitized_query
        extra_queries = search_queries[1:] if len(search_queries) > 1 else None
        with default_tracer.span(
            "rag.retrieve",
            trace_id=trace_id,
            attributes={"top_k": top_k, "use_hybrid": use_hybrid},
        ) as span:
            retrieved_chunks = self._retriever.retrieve(
                query=primary_query,
                top_k=top_k,
                filters=filters,
                use_hybrid=use_hybrid,
                extra_queries=extra_queries,
            )
            span.attributes["retrieved_count"] = len(retrieved_chunks)

        # 4. Generation & Citation Grounding
        with default_tracer.span("rag.generate", trace_id=trace_id) as span:
            gen_result = self._generator.generate(
                query=sanitized_query,
                results=retrieved_chunks,
                conversation_history=conversation_history,
            )
            span.attributes["model"] = gen_result.model
            span.attributes["grounding_score"] = gen_result.grounding_score
            span.attributes["prompt_tokens"] = gen_result.prompt_tokens
            span.attributes["completion_tokens"] = gen_result.completion_tokens

        # 5. Output Guardrails
        with default_tracer.span("guardrails.output", trace_id=trace_id) as span:
            output_check = self._output_guard.check(
                answer=gen_result.answer,
                citations=gen_result.citations,
                grounding_score=gen_result.grounding_score,
            )
            span.attributes["is_safe"] = output_check.is_safe
            span.attributes["hallucination_flag"] = output_check.hallucination_flag

        latency = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "[trace_id=%s] Completed RAG in %d ms (grounding=%.2f, citations=%d)",
            trace_id,
            latency,
            gen_result.grounding_score,
            len(gen_result.citations),
        )

        all_warnings = input_check.reasons + output_check.reasons
        return ChatResponse(
            answer=output_check.sanitized_answer,
            citations=gen_result.citations,
            grounding_score=gen_result.grounding_score,
            retrieval_count=len(retrieved_chunks),
            latency_ms=latency,
            trace_id=trace_id,
            model=gen_result.model,
            is_safe=output_check.is_safe,
            guardrail_warnings=all_warnings,
        )

    async def answer_stream(
        self,
        query: str,
        conversation_history: list[dict] | None = None,
        filters: dict | None = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        mask_pii: bool = True,
    ) -> AsyncIterator[str]:
        """Stream generated response for low-latency chat experience."""
        trace_id = str(uuid.uuid4())
        with default_tracer.span("guardrails.input", trace_id=trace_id):
            self._input_guard.mask_pii = mask_pii
            input_check = self._input_guard.check(query)
        if not input_check.is_safe:
            yield "Your request could not be processed due to safety policy violations."
            return

        with default_tracer.span("rag.retrieve", trace_id=trace_id):
            retrieved_chunks = self._retriever.retrieve(
                query=input_check.sanitized_query,
                top_k=top_k,
                filters=filters,
                use_hybrid=use_hybrid,
            )

        async for chunk in self._generator.generate_stream(
            query=input_check.sanitized_query,
            results=retrieved_chunks,
            conversation_history=conversation_history,
        ):
            yield chunk
