"""Application configuration via environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── API Keys ──────────────────────────────────────────
    google_api_key: str = ""
    use_mock_providers: bool = False  # Set to True or auto-detected if key is missing/dummy

    # ── Models ────────────────────────────────────────────
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"

    # ── Chunking ──────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Storage ───────────────────────────────────────────
    chroma_persist_dir: Path = Path("./data/chroma")
    upload_dir: Path = Path("./data/uploads")
    chroma_collection_name: str = "northstar"

    # ── Embeddings ────────────────────────────────────────
    embedding_batch_size: int = 100
    embedding_dimensions: int = 768

    # ── Retrieval ─────────────────────────────────────────
    retrieval_top_k: int = 10

    # ── Logging ───────────────────────────────────────────
    log_level: str = "INFO"

    # ── API Server ────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000


def get_settings() -> Settings:
    """Create a Settings instance (reads .env on first call)."""
    return Settings()
