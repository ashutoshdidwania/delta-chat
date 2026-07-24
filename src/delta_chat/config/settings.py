"""Application settings — env-driven configuration (no secrets in code)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from delta_chat.ports.llm import LLMProviderName


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "delta-chat"
    app_version: str = "0.1.0"
    api_prefix: str = ""
    environment: str = Field(default="development", validation_alias="ENVIRONMENT")

    data_dir: Path = Path("data")
    upload_dir: Path = Path("data/uploads")
    traces_dir: Path = Path("traces")

    # Security / API
    api_key: str | None = Field(default=None, validation_alias="API_KEY")
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000",
        validation_alias="CORS_ORIGINS",
        description="Comma-separated allowlist; use * only for local demos without credentials",
    )
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)  # 50 MiB
    max_chat_question_chars: int = Field(default=4000, ge=1, le=32_000)
    session_ttl_seconds: int = Field(default=3600, ge=60)
    max_sessions: int = Field(default=64, ge=1)
    trace_retention_files: int = Field(default=500, ge=10)

    llm_provider: LLMProviderName = LLMProviderName.OPENAI
    llm_model: str | None = None
    llm_temperature: float = 0.2
    llm_max_tokens: int | None = 1024

    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    openai_org_id: str | None = Field(default=None, validation_alias="OPENAI_ORG_ID")

    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    google_api_key: str | None = Field(default=None, validation_alias="GOOGLE_API_KEY")

    # retrieval: "hashing" (local/dev) or "sentence-transformers"
    embedding_backend: str = "hashing"
    embedding_dimensions: int = 64
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_fail_fast: bool = Field(
        default=False,
        description="If true, refuse to start when sentence-transformers cannot load",
    )

    @field_validator("openai_base_url")
    @classmethod
    def _validate_openai_base_url(cls, value: str | None) -> str | None:
        if not value:
            return value
        lowered = value.lower().rstrip("/")
        allowed_prefixes = (
            "https://api.openai.com",
            "https://openai.azure.com",
            "https://",  # allow other HTTPS hosts; block cleartext
        )
        if value.lower().startswith("http://") and "localhost" not in value.lower() and "127.0.0.1" not in value:
            raise ValueError("OPENAI_BASE_URL must use https (except localhost)")
        if not any(lowered.startswith(p) for p in allowed_prefixes):
            raise ValueError("OPENAI_BASE_URL host not allowed")
        return value

    def cors_origin_list(self) -> list[str]:
        parts = [p.strip() for p in self.cors_origins.split(",") if p.strip()]
        return parts or ["http://localhost:8000"]


def get_settings() -> Settings:
    return Settings()
