"""Centralised, validated configuration loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Day 13 persistent API
    day13_sqlite_path: Path = Path("output/day13/conversations.db")
    day13_qdrant_path: Path = Path("output/day7/qdrant")
    day13_collection: str = "day7_recursive"
    day13_max_turns: int = 5
    day13_top_k: int = 5

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Cloud provider (any OpenAI-compatible API: Groq, OpenAI, Together, ...)
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_model: str = "openai/gpt-oss-20b"
    cloud_reasoning_effort: str = "low"  # "" disables; only for reasoning models
    cloud_price_in_per_m: float = 0.075  # USD per 1M input tokens (verify on provider site)
    cloud_price_out_per_m: float = 0.30  # USD per 1M output tokens

    # Local provider
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_embedding_model: str = "nomic-embed-text"


@lru_cache
def get_settings() -> Settings:
    return Settings()
