"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the EU Regulation Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_path: str | None = None
    qdrant_timeout_seconds: float = 2.0

    # LLM provider (default: local Ollama for $0 spend)
    llm_provider: Literal["ollama", "openai"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 90.0

    # Retrieval / Embeddings (local PyTorch default; HTTP backends allow <200 MB RAM containers)
    embedding_provider: Literal["local", "ollama", "openai"] = "local"
    embedding_model: str = "BAAI/bge-m3"
    ollama_embed_model: str = "bge-m3"
    enable_reranker: bool = True

    # Operational & AI guardrails
    guardrails_backend: Literal["deterministic", "nemo"] = "deterministic"
    nemo_config_path: str = "config/nemo"
    max_query_chars: int = 1000
    max_daily_usd_spend: float = 0.0
    spend_reserve_usd: float = 0.02
    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60
    trusted_proxy_ips: str = "127.0.0.1,::1"
    guardrails_db_path: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
