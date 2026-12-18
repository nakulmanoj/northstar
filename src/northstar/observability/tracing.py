"""Observability and tracing module for tracking RAG pipeline spans."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

logger = logging.getLogger(__name__)


@dataclass
class Span:
    """A single traced unit of work."""

    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"

    def finish(self, status: str = "ok") -> None:
        self.end_time = time.perf_counter()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)
        self.status = status


class Tracer:
    """In-memory telemetry and trace collector with Langfuse / OTel compatibility."""

    def __init__(self) -> None:
        self._traces: dict[str, list[Span]] = {}

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Generator[Span, None, None]:
        """Context manager to trace a block of execution."""
        tid = trace_id or str(uuid.uuid4())
        span_obj = Span(name=name, trace_id=tid, attributes=attributes or {})
        if tid not in self._traces:
            self._traces[tid] = []
        self._traces[tid].append(span_obj)

        try:
            yield span_obj
            span_obj.finish("ok")
        except Exception as exc:
            span_obj.finish("error")
            span_obj.attributes["error"] = str(exc)
            raise
        finally:
            logger.debug(
                "[trace_id=%s] span '%s' took %.2f ms (status=%s)",
                tid,
                name,
                span_obj.duration_ms,
                span_obj.status,
            )

    def get_trace_spans(self, trace_id: str) -> list[Span]:
        """Fetch all recorded spans for a given trace."""
        return self._traces.get(trace_id, [])


default_tracer = Tracer()
