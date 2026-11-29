"""Application settings, read from environment variables (and a local .env file)."""

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. Field `database_url` is read from the variable DATABASE_URL, and so on."""

    # extra="ignore": .env also holds variables this class does not know yet (POSTGRES_*, keys).
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str

    # Corpus: one pinned Spring Boot version (a git tag) downloaded into corpus_dir.
    spring_boot_version: str = "v3.5.16"
    corpus_dir: Path = Path("data/raw")

    # Chunking rules from CLAUDE.md: 400-800 tokens, about 10% overlap.
    chunk_min_tokens: int = Field(default=400, gt=0)
    chunk_max_tokens: int = Field(default=800, gt=0)
    chunk_overlap_ratio: float = Field(default=0.10, ge=0, lt=0.5)

    @model_validator(mode="after")
    def check_chunk_sizes(self) -> Self:
        if self.chunk_min_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_min_tokens must be smaller than chunk_max_tokens")
        return self


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them, so the environment is read a single time."""
    return Settings()
