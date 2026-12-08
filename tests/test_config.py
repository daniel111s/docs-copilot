import pytest
from pydantic import ValidationError

from docs_copilot.config import Settings

DB_URL = "postgresql://user:secret@localhost:5432/testdb"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the variables Settings reads, so a developer's shell cannot change the result."""
    for name in (
        "DATABASE_URL",
        "SPRING_BOOT_VERSION",
        "CORPUS_DIR",
        "CHUNK_MIN_TOKENS",
        "CHUNK_MAX_TOKENS",
        "CHUNK_OVERLAP_RATIO",
        "VOYAGE_API_KEY",
        "EMBEDDING_MAX_BATCH_TOKENS",
        "EMBEDDING_REQUESTS_PER_MINUTE",
        "EMBEDDING_TOKENS_PER_MINUTE",
        "EMBEDDING_MAX_BATCH_TEXTS",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_ROUTING_PROVIDER",
        "LLM_REASONING_EFFORT",
        "JUDGE_PROVIDER",
        "JUDGE_MODEL",
        "JUDGE_ROUTING_PROVIDER",
        "JUDGE_EFFORT",
        "OPENROUTER_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
    ):
        monkeypatch.delenv(name, raising=False)


def make_settings() -> Settings:
    # _env_file=None: unit tests must not read the developer's real .env file.
    return Settings(_env_file=None)


def test_database_url_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    assert make_settings().database_url == DB_URL


def test_defaults_match_the_project_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    settings = make_settings()

    assert settings.spring_boot_version == "v3.5.16"
    assert settings.chunk_min_tokens == 400
    assert settings.chunk_max_tokens == 800
    assert settings.chunk_overlap_ratio == 0.10


def test_values_can_be_overridden_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "600")

    assert make_settings().chunk_max_tokens == 600


def test_missing_database_url_fails_at_startup() -> None:
    with pytest.raises(ValidationError, match="database_url"):
        make_settings()


def test_min_tokens_must_be_smaller_than_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("CHUNK_MIN_TOKENS", "900")

    with pytest.raises(ValidationError, match="chunk_min_tokens"):
        make_settings()


@pytest.mark.parametrize("ratio", ["-0.1", "0.5", "1.2"])
def test_overlap_ratio_must_be_small(monkeypatch: pytest.MonkeyPatch, ratio: str) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("CHUNK_OVERLAP_RATIO", ratio)

    with pytest.raises(ValidationError, match="chunk_overlap_ratio"):
        make_settings()


def test_embedding_defaults_match_voyage_4_lite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    settings = make_settings()

    assert settings.embedding_model == "voyage-4-lite"
    assert settings.embedding_dimensions == 1024
    assert settings.voyage_api_key is None  # only needed when embeddings are computed


def test_llm_calls_go_through_openrouter_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    settings = make_settings()

    assert (settings.llm_provider, settings.judge_provider) == ("openrouter", "openrouter")
    assert settings.llm_model == "google/gemini-3.5-flash-lite"
    assert settings.llm_routing_provider == "google-ai-studio"
    assert settings.judge_model == "qwen/qwen4-35b-a3b"
    assert settings.judge_routing_provider == "alibaba"
    assert settings.judge_effort == "low"
    assert settings.openrouter_api_key is None  # only needed when a model is called


def test_routing_provider_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("LLM_ROUTING_PROVIDER", "")  # e.g. for a free model with any provider

    assert make_settings().llm_routing_provider is None


def test_unknown_reasoning_effort_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("LLM_REASONING_EFFORT", "tiny")

    with pytest.raises(ValidationError, match="llm_reasoning_effort"):
        make_settings()


def test_unknown_judge_effort_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("JUDGE_EFFORT", "tiny")

    with pytest.raises(ValidationError, match="judge_effort"):
        make_settings()


def test_reranker_defaults_to_voyage_rerank_3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    settings = make_settings()

    assert settings.reranker_model == "rerank-3"
    assert settings.reranker_url == "https://api.voyageai.com/v1/rerank"


def test_api_key_is_hidden_when_settings_are_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-secret-value")

    settings = make_settings()

    assert "pa-secret-value" not in repr(settings)
    assert settings.voyage_api_key is not None
    assert settings.voyage_api_key.get_secret_value() == "pa-secret-value"


def test_rate_limits_can_be_lowered_for_an_account_without_a_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("EMBEDDING_MAX_BATCH_TOKENS", "10000")
    monkeypatch.setenv("EMBEDDING_REQUESTS_PER_MINUTE", "3")

    settings = make_settings()

    assert (settings.embedding_max_batch_tokens, settings.embedding_requests_per_minute) == (
        10000,
        3,
    )


def test_batch_size_cannot_exceed_the_api_limit_of_1000_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("EMBEDDING_MAX_BATCH_TEXTS", "1001")

    with pytest.raises(ValidationError, match="embedding_max_batch_texts"):
        make_settings()


def test_one_batch_cannot_be_larger_than_the_tokens_allowed_per_minute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("EMBEDDING_TOKENS_PER_MINUTE", "10000")  # batch default is 100,000

    with pytest.raises(ValidationError, match="embedding_max_batch_tokens"):
        make_settings()


def test_retrieval_returns_five_chunks_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)

    assert make_settings().retrieval_top_k == 5


def test_retrieval_variant_is_vector_rerank_by_default_and_can_be_switched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    assert make_settings().retrieval_variant == "vector_rerank"

    for variant in ("hybrid", "vector_rerank", "hybrid_rerank"):
        monkeypatch.setenv("RETRIEVAL_VARIANT", variant)
        assert make_settings().retrieval_variant == variant


def test_unknown_retrieval_variant_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("RETRIEVAL_VARIANT", "bm25")

    with pytest.raises(ValidationError, match="retrieval_variant"):
        make_settings()
