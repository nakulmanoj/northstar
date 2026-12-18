"""FastAPI application factory with middleware, logging, and routing."""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from northstar.api.routes import chat, health, ingest, search, traces
from northstar.config import get_settings
from northstar.observability import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown lifecycle."""
    settings = get_settings()
    setup_logging(settings.log_level)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="NorthStar",
        description="Enterprise GenAI Knowledge Assistant API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ── Middleware ─────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_correlation_and_timing(request: Request, call_next):
        """Inject correlation ID and track request execution duration."""
        corr_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Correlation-ID"] = corr_id
        response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"
        return response

    # ── Routes ────────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(search.router)
    app.include_router(chat.router)
    app.include_router(traces.router)

    return app


app = create_app()
