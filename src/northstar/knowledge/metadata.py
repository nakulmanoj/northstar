"""Document metadata tracking (lightweight JSON store).

For Phase 1 we use a simple JSON file.  In production this
would be backed by PostgreSQL for concurrent access and querying.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from northstar.config import Settings, get_settings

logger = logging.getLogger(__name__)


class MetadataStore:
    """Tracks document-level metadata: source, type, chunk count, status."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._store_path = self._settings.chroma_persist_dir / "metadata.json"
        self._data: dict[str, dict] = {}
        self._load()

    # ── Persistence ───────────────────────────────────────

    def _load(self) -> None:
        if self._store_path.exists():
            with open(self._store_path, "r", encoding="utf-8") as f:
                self._data = json.load(f)
            logger.debug("Loaded metadata for %d document(s)", len(self._data))

    def _save(self) -> None:
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._store_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, default=str)

    # ── CRUD ──────────────────────────────────────────────

    def register_document(
        self,
        doc_id: str,
        source: str,
        doc_type: str,
        chunk_count: int,
    ) -> None:
        """Record a newly ingested document."""
        self._data[doc_id] = {
            "source": source,
            "doc_type": doc_type,
            "chunk_count": chunk_count,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "status": "indexed",
        }
        self._save()
        logger.info(
            "Registered document %s (%s, %d chunks)",
            doc_id[:8],
            source,
            chunk_count,
        )

    def get_document(self, doc_id: str) -> dict | None:
        """Fetch metadata for a single document."""
        return self._data.get(doc_id)

    def find_by_source(self, source: str) -> list[str]:
        """Return all doc_ids matching a given source filename."""
        return [did for did, meta in self._data.items() if meta.get("source") == source]

    def list_documents(self) -> list[dict]:
        """Return metadata for all registered documents."""
        return [{"doc_id": did, **meta} for did, meta in self._data.items()]

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document's metadata record."""
        if doc_id in self._data:
            del self._data[doc_id]
            self._save()
            return True
        return False
