"""Application settings, read from environment variables (and a local .env file)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The retrieval variants that exist. Defined here, not in retrieval/, because retrieval imports
# the embedding client, which imports this module.
RetrievalVariant = Literal["vector", "hybrid", "vector_rerank", "hybrid_rerank"]

# Effort levels of the Anthropic API (output_config.effort). OpenRouter accepts all of them too.
JudgeEffort = Literal["low", "medium", "high", "xhigh", "max"]

# OpenRouter's reasoning.effort values. It maps them to each model's own setting.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

LANGFUSE_EU_HOST = "https://cloud.langfuse.com"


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

    # Tokenizer of the embedding model, pinned to one Hugging Face revision and one file checksum,
    # so chunk sizes are counted the way the model counts them, the same way on every run.
    tokenizer_url: str = (
        "https://huggingface.co/MongoDB/voyage-4-lite/resolve/"
        "0335ddf7698395712e3220733b4079006951cfef/tokenizer.json"
    )
    tokenizer_sha256: str = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    tokenizer_path: Path = Path("data/tokenizer/voyage-4-lite.json")

    # OpenRouter: one key and one bill for every LLM call (answers and judge). Model ids are
    # OpenRouter's ("google/...", "anthropic/..."). A routing provider pins the company that runs
    # the model, so eval runs stay comparable; set it empty to let OpenRouter choose.
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Answer generation. LLM_PROVIDER picks the client in generation/llm_client.py; "gemini"
    # calls Google directly (then LLM_MODEL=gemini-3.5-flash-lite) and is kept as a fallback.
    llm_provider: Literal["openrouter", "gemini", "anthropic"] = "openrouter"
    llm_model: str = "google/gemini-3.5-flash-lite"
    llm_routing_provider: str | None = "google-ai-studio"
    llm_reasoning_effort: ReasoningEffort = "minimal"  # little thinking: answers come from context
    llm_max_output_tokens: int = Field(default=1024, gt=0)
    # Direct Gemini only. OpenRouter returns the billed cost itself, so it needs no prices.
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    llm_thinking_level: str = "MINIMAL"
    llm_price_input_per_million: float = 0.30
    llm_price_output_per_million: float = 2.50
    anthropic_api_key: SecretStr | None = None

    # The LLM judge in the answer evals. A different model family from the answer model, so the
    # judge does not grade its own answers. Qwen4 35B A3B was chosen by calibration against
    # labelled answers (DC-18, docs/decisions.md): the cheapest judge that met the criterion.
    # No temperature is sent, so the judge is not deterministic: its consistency is measured.
    # JUDGE_PROVIDER=anthropic (then JUDGE_MODEL=claude-haiku-5-5) or gemini call a provider
    # directly, kept as a fallback; the prices below are used only there.
    judge_provider: Literal["openrouter", "anthropic", "gemini"] = "openrouter"
    judge_model: str = "qwen/qwen4-35b-a3b"
    judge_routing_provider: str | None = "alibaba"  # Qwen's own provider
    judge_effort: JudgeEffort = "low"  # how much the model thinks
    judge_max_output_tokens: int = Field(default=2048, gt=0)  # thinking counts toward it
    judge_price_input_per_million: float = 0.10
    judge_price_output_per_million: float = 0.50

    # Logging. A command run writes its JSON lines to runs_dir (not committed). The API logs the
    # text of user questions only with LOG_QUESTIONS=true; by default only length and checksum.
    runs_dir: Path = Path("runs")
    log_questions: bool = False

    # Tracing (telemetry.py): spans go to Langfuse over OTLP/HTTP when both keys are set; without
    # them tracing is off. The secret key stays a SecretStr; only the host is logged.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = LANGFUSE_EU_HOST

    prompts_dir: Path = Path("prompts")
    answer_prompt_version: str = "answer_v1"  # a new prompt is a new file, never an edit

    # Retrieval: how many chunks go to the model as context, and how they are found
    # (retrieval/variants.py).
    retrieval_top_k: int = Field(default=5, gt=0)
    # vector_rerank since DC-27: the paired comparison with vector (docs/decisions.md).
    retrieval_variant: RetrievalVariant = "vector_rerank"

    # Embeddings (Voyage AI). The key is optional here because only the embedding step needs it;
    # SecretStr keeps it out of logs and repr().
    voyage_api_key: SecretStr | None = None
    embedding_url: str = "https://api.voyageai.com/v1/embeddings"
    embedding_model: str = "voyage-4-lite"
    embedding_dimensions: int = 1024
    embedding_price_per_million_tokens: float = 0.02  # USD, used only to log the cost

    # Reranker (Voyage AI, same key as the embeddings), used by the *_rerank variants.
    # Billed tokens = question tokens x documents + all document tokens.
    reranker_url: str = "https://api.voyageai.com/v1/rerank"
    reranker_model: str = "rerank-3"
    reranker_price_per_million_tokens: float = 0.05  # USD list price, after the free tokens

    # Request limits. Defaults fit a Voyage account with a payment method (Tier 1: 2000 requests
    # and 16M tokens per minute). Without a card the dashboard showed 3 requests and 10,000 tokens
    # per minute: set EMBEDDING_REQUESTS_PER_MINUTE=3, EMBEDDING_TOKENS_PER_MINUTE=10000 and
    # EMBEDDING_MAX_BATCH_TOKENS=10000.
    # The API itself allows at most 1000 texts and 1M tokens per request for voyage-4-lite.
    embedding_max_batch_texts: int = Field(default=128, gt=0, le=1000)
    embedding_max_batch_tokens: int = Field(default=100_000, gt=0, le=1_000_000)
    embedding_requests_per_minute: int = Field(default=2000, gt=0)
    embedding_tokens_per_minute: int = Field(default=16_000_000, gt=0)

    @field_validator("llm_routing_provider", "judge_routing_provider", mode="before")
    @classmethod
    def empty_routing_provider_means_none(cls, value: object) -> object:
        """LLM_ROUTING_PROVIDER= (empty) in .env means: do not pin a provider."""
        return None if value == "" else value

    @field_validator("langfuse_public_key", "langfuse_secret_key", mode="before")
    @classmethod
    def empty_key_means_none(cls, value: object) -> object:
        """LANGFUSE_PUBLIC_KEY= (empty, as in .env.example) means: no key, tracing off."""
        return None if value == "" else value

    @field_validator("langfuse_host", mode="before")
    @classmethod
    def empty_host_means_eu_cloud(cls, value: object) -> object:
        return LANGFUSE_EU_HOST if value == "" else value

    @model_validator(mode="after")
    def check_embedding_batch_fits_the_minute(self) -> Self:
        if self.embedding_max_batch_tokens > self.embedding_tokens_per_minute:
            raise ValueError(
                "embedding_max_batch_tokens must not exceed embedding_tokens_per_minute"
            )
        return self

    @model_validator(mode="after")
    def check_chunk_sizes(self) -> Self:
        if self.chunk_min_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_min_tokens must be smaller than chunk_max_tokens")
        return self


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them, so the environment is read a single time."""
    return Settings()
