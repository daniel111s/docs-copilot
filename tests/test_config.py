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
