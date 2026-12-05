"""Configuration management for Support RAG using pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderType = Literal["gemini", "openai_compatible", "ollama", "mock"]
EmbeddingBackendType = Literal[
    "local_tfidf",
    "sentence_transformers",
    "gemini",
    "openai_compatible",
]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="SUPPORT_RAG_",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM Provider
    provider: ProviderType = Field(default="gemini")
    model: str = Field(default="gemini-3.5-flash-lite")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    request_timeout_s: float = Field(default=30.0, gt=0.0)

    # API Keys (supporting standard aliases)
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "SUPPORT_RAG_GEMINI_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ),
    )
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "SUPPORT_RAG_OPENAI_API_KEY",
            "GITHUB_TOKEN",
            "OPENAI_API_KEY",
        ),
    )
    openai_base_url: str = Field(default="https://models.github.ai/inference")
    ollama_base_url: str = Field(default="http://localhost:11434")

    # Embeddings
    embedding_backend: EmbeddingBackendType = Field(default="local_tfidf")
    embedding_model: str = Field(default="paraphrase-multilingual-mpnet-base-v2")
    embedding_dim: int = Field(default=256, ge=32, le=4096)

    # Storage & Ingestion
    chroma_path: Path = Field(default=Path("./chroma_db_support"))
    collection_name: str = Field(default="support_kb")
    data_path: Path = Field(default=Path("./data/sample_support_kb.jsonl"))
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)

    # Corrective RAG parameters
    top_k: int = Field(default=5, ge=1, le=20)
    max_retries: int = Field(default=2, ge=0, le=5)
    min_relevance_score: float = Field(default=0.25, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    max_history_turns: int = Field(default=10, ge=1, le=50)

    # Telegram
    telegram_bot_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "SUPPORT_RAG_TELEGRAM_BOT_TOKEN",
            "TELEGRAM_BOT_TOKEN",
        ),
    )

    # FastAPI
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)


def get_settings(**overrides: object) -> Settings:
    """Return a Settings instance with optional runtime overrides."""
    return Settings(**overrides)  # type: ignore[arg-type]
