"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings sourced from the .env file."""

    DATABASE_URL: str
    GEMINI_API_KEY: str = ""
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIM: int = 768
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    JUDGE_MODEL: str = ""
    MIN_SCORE: float = 0.35
    MIN_VECTOR_SCORE: float = 0.35
    MIN_RERANK_SCORE: float = 0.3
    TOP_K: int = 5
    CHUNK_SET: str = "default"
    RETRIEVAL_MODE: Literal["vector", "keyword", "hybrid"] = "vector"
    HYBRID_CANDIDATE_POOL: int = 20
    RRF_K: int = 60
    RERANKER: Literal["none", "cohere", "llm"] = "none"
    RERANK_CANDIDATES: int = 20
    RERANK_TOP_K: int = 5
    REWRITE: Literal["off", "auto", "always"] = "auto"
    COHERE_API_KEY: str = ""
    COHERE_RERANK_MODEL: str = "rerank-v3.5"
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    RATE_LIMIT_PER_MINUTE: int = 10
    DAILY_REQUEST_CAP: int = 200
    ADMIN_TOKEN: str = ""
    LLM_INPUT_PRICE_PER_1M_USD: float = 0.075
    LLM_OUTPUT_PRICE_PER_1M_USD: float = 0.30
    EMBEDDING_PRICE_PER_1M_USD: float = 0.0

    @property
    def cors_origins_list(self) -> list[str]:
        """Return configured CORS origins as a cleaned list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
