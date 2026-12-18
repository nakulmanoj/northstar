"""Chat endpoints for grounded question answering."""

from __future__ import annotations

import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from northstar.api.schemas import ChatRequest, ChatResponseSchema, CitationItem
from northstar.config import get_settings
from northstar.rag.pipeline import RAGPipeline

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponseSchema)
def chat_endpoint(request: ChatRequest) -> ChatResponseSchema:
    """Answer user questions with citation grounding, guardrails, and hybrid retrieval."""
    settings = get_settings()
    pipeline = RAGPipeline(settings)

    history = (
        [{"role": m.role, "content": m.content} for m in request.conversation_history]
        if request.conversation_history
        else None
    )

    response = pipeline.answer(
        query=request.query,
        conversation_history=history,
        filters=request.filters,
        top_k=request.top_k,
        use_hybrid=request.use_hybrid,
        mask_pii=request.mask_pii,
        conversation_id=request.conversation_id,
    )

    citations = [
        CitationItem(
            ref=c.ref,
            source=c.source,
            page=c.page,
            section=c.section,
            snippet=c.snippet,
            score=c.score,
        )
        for c in response.citations
    ]

    return ChatResponseSchema(
        answer=response.answer,
        citations=citations,
        grounding_score=response.grounding_score,
        retrieval_count=response.retrieval_count,
        latency_ms=response.latency_ms,
        trace_id=response.trace_id,
        model=response.model,
        is_safe=response.is_safe,
        guardrail_warnings=response.guardrail_warnings,
    )


@router.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """Stream answer tokens via Server-Sent Events (SSE)."""
    settings = get_settings()
    pipeline = RAGPipeline(settings)

    history = (
        [{"role": m.role, "content": m.content} for m in request.conversation_history]
        if request.conversation_history
        else None
    )

    async def event_generator():
        async for chunk in pipeline.answer_stream(
            query=request.query,
            conversation_history=history,
            filters=request.filters,
            top_k=request.top_k,
            use_hybrid=request.use_hybrid,
            mask_pii=request.mask_pii,
        ):
            yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
