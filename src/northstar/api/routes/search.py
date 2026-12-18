"""Semantic search endpoint."""

from fastapi import APIRouter

from northstar.api.schemas import ChunkResult, SearchRequest, SearchResponse
from northstar.config import get_settings
from northstar.rag.retriever import Retriever

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search_knowledge_base(request: SearchRequest) -> SearchResponse:
    """Search the knowledge base using semantic similarity.

    Returns the top-k most relevant chunks with scores and source metadata.
    """
    settings = get_settings()
    retriever = Retriever(settings)

    results = retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        filters=request.filters,
    )

    chunk_results = [
        ChunkResult(
            chunk_id=r.chunk.chunk_id,
            content=r.chunk.content,
            score=round(r.score, 4),
            source=r.source,
            page=r.page,
            section=r.section,
            metadata=r.chunk.metadata,
        )
        for r in results
    ]

    return SearchResponse(
        query=request.query,
        results=chunk_results,
        total_results=len(chunk_results),
    )
