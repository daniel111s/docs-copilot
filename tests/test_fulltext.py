"""Full-text retrieval tests on a real Postgres. Vectors are unused here, so they are dummies."""

from collections.abc import AsyncIterator

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
from docs_copilot.retrieval.fulltext import retrieve_by_text

pytestmark = pytest.mark.integration

VERSION = "v3.5.16"
URL = "https://docs.spring.io/spring-boot/3.5/reference/"

CONTENTS = [
    "Set spring.data.redis.host to the Redis server host. Redis connections are pooled.",
    "Logging levels are configured with logging.level properties.",
    "Redis is mentioned once here, next to caching.",
    "The actuator exposes health and metrics endpoints.",
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def chunk(position: int, content: str) -> ChunkRecord:
    page = "data/nosql.html"
    return ChunkRecord(
        source_path=page,
        source_url=URL + page,
        heading_path=("NoSQL", f"Section {position}"),
        position=position,
        content=content,
        token_count=5,
    )


@pytest.fixture
async def corpus(
    db_connection: psycopg.Connection[TupleRow], test_database_url: str
) -> AsyncIterator[psycopg.AsyncConnection[TupleRow]]:
    db_connection.execute("DROP TABLE IF EXISTS chunks, embedding_cache")
    apply_schema(db_connection, dimensions=3)
    chunks = [chunk(position, content) for position, content in enumerate(CONTENTS)]
    replace_chunks(db_connection, VERSION, chunks, [[1.0, 0.0, 0.0]] * len(chunks))
    db_connection.commit()
    async with await psycopg.AsyncConnection.connect(test_database_url) as connection:
        yield connection


@pytest.mark.anyio
async def test_a_long_question_finds_chunks_that_share_only_some_of_its_words(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    # No chunk has every word of the question, so AND semantics would find nothing.
    question = "Why does my application ignore the Redis host I set in application.yml?"

    results = await retrieve_by_text(corpus, question, corpus_version=VERSION, k=5)

    contents = [r.content for r in results]
    assert contents[0] == CONTENTS[0]  # "redis" twice and "host" twice
    assert CONTENTS[2] in contents  # "redis" once
    assert CONTENTS[3] not in contents  # no word in common


@pytest.mark.anyio
async def test_a_dotted_property_name_matches_as_one_word(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    results = await retrieve_by_text(
        corpus, "what is spring.data.redis.host for", corpus_version=VERSION, k=5
    )

    assert [r.content for r in results] == [CONTENTS[0]]


@pytest.mark.anyio
async def test_words_are_stemmed(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    results = await retrieve_by_text(corpus, "configuring endpoint", corpus_version=VERSION, k=5)

    assert {r.content for r in results} == {CONTENTS[1], CONTENTS[3]}


@pytest.mark.anyio
async def test_scores_are_positive_and_best_first(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    results = await retrieve_by_text(corpus, "redis host", corpus_version=VERSION, k=5)

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


@pytest.mark.anyio
async def test_k_limits_the_results(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    results = await retrieve_by_text(corpus, "redis", corpus_version=VERSION, k=1)

    assert len(results) == 1


@pytest.mark.anyio
async def test_a_question_of_stop_words_only_finds_nothing(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    assert await retrieve_by_text(corpus, "what is the", corpus_version=VERSION, k=5) == []


@pytest.mark.anyio
async def test_only_the_requested_corpus_version_is_searched(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    assert await retrieve_by_text(corpus, "redis", corpus_version="v9.9.9", k=5) == []


@pytest.mark.anyio
async def test_empty_question_is_rejected(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    with pytest.raises(ValueError, match="question"):
        await retrieve_by_text(corpus, "  ", corpus_version=VERSION)
