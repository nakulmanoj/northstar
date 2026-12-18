"""Health check endpoint."""

from fastapi import APIRouter

from northstar.api.schemas import HealthResponse
from northstar.knowledge.metadata import MetadataStore
from northstar.knowledge.vectorstore import VectorStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return API health status and index statistics."""
    try:
        vs = VectorStore()
        ms = MetadataStore()
        return HealthResponse(
            status="ok",
            chunks_indexed=vs.count(),
            documents_indexed=len(ms.list_documents()),
        )
    except Exception:
        return HealthResponse(status="degraded")
