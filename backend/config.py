"""Application settings loaded from environment variables.

Precedence (highest first): real environment variables, `.env.local`
(written by `neon env pull` / `neon deploy`), then `.env`.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _to_sqlalchemy_url(url: str) -> str:
    """Force the psycopg (v3) driver for SQLAlchemy regardless of how the URL is spelled."""
    for prefix in ("postgresql+psycopg://", "postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Database (Neon) ---
    # Pooled connection (PgBouncer, transaction mode) for normal app traffic.
    database_url: str = "postgresql://postgres:postgres@localhost:5432/recruiter"
    # Direct connection for migrations / DDL. Falls back to DATABASE_URL.
    database_url_unpooled: str | None = None

    # --- LLM ---
    # gemini | openai | heuristic  (heuristic = offline rule-based parser, no API key needed)
    llm_provider: str = "gemini"
    llm_api_key: str | None = None
    llm_model: str | None = None  # defaults per provider when unset
    llm_max_input_chars: int = 30_000

    # --- Embeddings ---
    # gemini | openai | local (sentence-transformers) | hash (deterministic offline fallback)
    embedding_provider: str = "local"
    embedding_model: str | None = None
    embedding_dim: int = 768

    # --- Hybrid matching weights (used by Module 2) ---
    weight_embedding: float = 0.60
    weight_keyword: float = 0.40

    # --- Neon Object Storage (S3-compatible). AWS-standard names injected by Neon. ---
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_endpoint_url_s3: str | None = None
    aws_region: str | None = None
    resume_bucket: str = "uploads"

    # --- Hugging Face (dataset seeding; needed for gated datasets) ---
    hf_token: str | None = None

    # --- Local storage fallbacks ---
    resume_storage_dir: str = "storage/resumes"
    sheet_storage_dir: str = "storage/sheets"
    max_upload_bytes: int = 10 * 1024 * 1024

    # --- Google Sheets two-way sync ---
    # Path to service-account JSON file or raw JSON string (enables private read + write-back).
    google_service_account_json: str | None = None
    # Background auto-sync interval in seconds (0 disables background poller)
    google_sheet_poll_seconds: int = 20

    # --- Email (Module 3) ---
    smtp_host: str = "localhost"
    smtp_port: int = 1025
    smtp_user: str | None = None
    smtp_password: str | None = None
    sender_email: str = "recruiter-bot@company.com"

    # --- Frontend ---
    api_base_url: str = Field(default="http://localhost:8000/api/v1")

    @property
    def sqlalchemy_url(self) -> str:
        return _to_sqlalchemy_url(self.database_url)

    @property
    def sqlalchemy_migration_url(self) -> str:
        return _to_sqlalchemy_url(self.database_url_unpooled or self.database_url)

    @property
    def object_storage_enabled(self) -> bool:
        return bool(self.aws_access_key_id and self.aws_secret_access_key and self.aws_endpoint_url_s3)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
