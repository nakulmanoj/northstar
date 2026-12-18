"""Pydantic models for API request / response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

# ── Ingest ────────────────────────────────────────────────


class IngestResponse(BaseModel):
    """Response after ingesting a document."""

    document_id: str | None = None
    chunks_created: int = 0
    status: str = "pending"


# ── Search ────────────────────────────────────────────────


class SearchRequest(BaseModel):
    """Semantic search request."""

    query: str = Field(..., min_length=1, max_length=2000, description="Search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results")
    filters: dict | None = Field(default=None, description="Metadata filters")


class ChunkResult(BaseModel):
    """A single search result."""

    chunk_id: str
    content: str
    score: float
    source: str = ""
    page: int | None = None
    section: str | None = None
    metadata: dict = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Search results with metadata."""

    query: str
    results: list[ChunkResult]
    total_results: int


# ── Chat ──────────────────────────────────────────────────


class ChatMessage(BaseModel):
    """A message in a multi-turn conversation."""

    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message text")


class ChatRequest(BaseModel):
    """Question answering request."""

    query: str = Field(..., min_length=1, max_length=4000, description="User question")
    conversation_id: str | None = Field(default=None, description="Optional conversation UUID")
    conversation_history: list[ChatMessage] | None = Field(
        default=None, description="Prior conversation turns for context"
    )
    filters: dict | None = Field(default=None, description="Metadata filters")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of retrieved chunks")
    use_hybrid: bool = Field(default=True, description="Enable hybrid (vector + BM25) search")
    mask_pii: bool = Field(default=True, description="Enable PII redaction in input guardrail")


class CitationItem(BaseModel):
    """A citation mapping from an answer reference to a source."""

    ref: int
    source: str
    page: int | None = None
    section: str | None = None
    snippet: str
    score: float


class ChatResponseSchema(BaseModel):
    """Answer with source citations and safety metadata."""

    answer: str
    citations: list[CitationItem]
    grounding_score: float
    retrieval_count: int
    latency_ms: int
    trace_id: str
    model: str
    is_safe: bool = True
    guardrail_warnings: list[str] = Field(default_factory=list)


# ── Observability ─────────────────────────────────────────


class SpanItem(BaseModel):
    """A single traced pipeline span."""

    span_id: str
    name: str
    duration_ms: float
    status: str
    attributes: dict = Field(default_factory=dict)


class TraceResponse(BaseModel):
    """Trace details containing recorded execution spans."""

    trace_id: str
    spans: list[SpanItem]


# ── Health ────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """API health check response."""

    status: str = "ok"
    version: str = "0.1.0"
    chunks_indexed: int = 0
    documents_indexed: int = 0
