"""
Configuration module for Mini Agentic AI Platform.

Loads all runtime settings from environment variables and/or a .env file using
Pydantic BaseSettings. A singleton ``settings`` instance is exported — import
this object everywhere rather than reading ``os.environ`` directly.

Usage::

    from src.config import settings

    print(settings.llm_provider)   # "groq"
    print(settings.llm_model)      # "llama-3.3-70b-versatile"
"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings, sourced from environment variables / .env file.

    All fields are typed and documented.  Pydantic will raise a clear
    ValidationError at startup if a required value is missing or malformed,
    making configuration problems immediately visible.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # silently ignore unknown env vars
        case_sensitive=False,  # GROQ_API_KEY == groq_api_key
    )

    # ------------------------------------------------------------------
    # LLM Provider — Primary (Groq)
    # ------------------------------------------------------------------
    groq_api_key: str = Field(
        default="",
        description=(
            "Groq API key. Free tier available at console.groq.com. "
            "Required when LLM_PROVIDER=groq."
        ),
    )
    gemini_api_key: str = Field(
        default="",
        description="Google AI Studio API key.",
    )
    llm_provider: Literal["groq", "openai", "gemini", "mock"] = Field(
        default="groq",
        description="Active LLM backend: 'groq' | 'openai' | 'gemini' | 'mock'. "
        "'mock' uses canned responses — no API key required (CI/testing).",
    )
    llm_model: str = Field(
        default="llama-3.1-8b-instant",
        description=(
            "Model identifier passed to the active provider. "
            "Default: Groq's llama-3.1-8b-instant (fast, capable, free tier)."
        ),
    )

    # ------------------------------------------------------------------
    # LLM Provider — Fallback (OpenAI/Gemini)
    # ------------------------------------------------------------------
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Only required when LLM_PROVIDER=openai.",
    )

    # ------------------------------------------------------------------
    # Embeddings (fully local, no API key required)
    # ------------------------------------------------------------------
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description=(
            "HuggingFace sentence-transformers model for local embeddings. "
            "Downloaded once on first run (~130 MB) and cached at embedding_cache_dir."
        ),
    )
    embedding_cache_dir: str = Field(
        default="./.cache/embeddings",
        description="Filesystem path where downloaded embedding model weights are cached.",
    )

    # ------------------------------------------------------------------
    # Runtime / Observability
    # ------------------------------------------------------------------
    log_level: str = Field(
        default="INFO",
        description="Structlog minimum level: DEBUG | INFO | WARNING | ERROR.",
    )
    trace_output_dir: str = Field(
        default="./traces",
        description=(
            "Root directory for trace JSONL output files. "
            "Each run creates a subdirectory: traces/<run_id>/trace.jsonl."
        ),
    )

    # ------------------------------------------------------------------
    # Safety / Policy
    # ------------------------------------------------------------------
    max_blast_radius: int = Field(
        default=3,
        ge=1,
        le=20,
        description=(
            "Maximum number of downstream services that a single remediation action "
            "is allowed to affect. Exceeding this triggers a safety BLOCK."
        ),
    )
    autonomy_tier: str = Field(
        default="supervised",
        description=(
            "Controls how much the orchestrator executes without human approval. "
            "'supervised' = human approves every action. "
            "'semi-auto' = human approves destructive actions only. "
            "'full-auto' = no human approvals (use only in staging)."
        ),
    )


# ---------------------------------------------------------------------------
# Singleton — import this everywhere; do NOT instantiate Settings() elsewhere.
# ---------------------------------------------------------------------------
settings = Settings()
