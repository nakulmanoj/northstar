"""Document ingestion endpoint."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from northstar.api.schemas import IngestResponse
from northstar.config import get_settings
from northstar.ingestion.parsers import SUPPORTED_EXTENSIONS
from northstar.ingestion.pipeline import IngestPipeline

router = APIRouter(tags=["ingestion"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and ingest a document into the knowledge base.

    Accepts any supported file type as multipart form data.
    The file is parsed, chunked, embedded, and indexed automatically.
    """
    settings = get_settings()
    upload_dir = settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Validate extension
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type: '{suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    # Persist the upload
    file_path = upload_dir / filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Run the ingestion pipeline
    try:
        pipeline = IngestPipeline(settings)
        result = pipeline.ingest_file(file_path)
        return IngestResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")
