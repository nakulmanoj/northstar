"""Observability trace inspection endpoints."""

from fastapi import APIRouter, HTTPException

from northstar.api.schemas import SpanItem, TraceResponse
from northstar.observability.tracing import default_tracer

router = APIRouter(tags=["observability"])


@router.get("/traces/{trace_id}", response_model=TraceResponse)
def get_trace(trace_id: str) -> TraceResponse:
    """Return recorded execution spans for a given trace ID."""
    spans = default_tracer.get_trace_spans(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
    return TraceResponse(
        trace_id=trace_id,
        spans=[
            SpanItem(
                span_id=s.span_id,
                name=s.name,
                duration_ms=s.duration_ms,
                status=s.status,
                attributes=s.attributes,
            )
            for s in spans
        ],
    )
