"""Vector retrieval tests on a real Postgres with tiny 3-number vectors."""

from collections.abc import AsyncIterator

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
from docs_copilot.retrieval.vector import RetrievedChunk, retrieve_by_vector

pytestmark = pytest.mark.integration

VERSION = "v3.5.16"
URL = "https://docs.spring.io/spring-boot/3.5/reference/"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class FakeEmbedder:
    """Returns a fixed vector for the question and remembers which questions it got."""

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.questions: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.questions.append(text)
        return self.vector


def chunk(position: int, content: str, page: str = "features/yaml.html") -> ChunkRecord:
    return ChunkRecord(
        source_path=page,
        source_url=URL + page,
        heading_path=("Externalized Configuration", f"Section {position}"),
        position=position,
        content=content,
        token_count=5,
    )


@pytest.fixture
async def corpus(
    db_connection: psycopg.Connection[TupleRow], test_database_url: str
) -> AsyncIterator[psycopg.AsyncConnection[TupleRow]]:
    """Three chunks pointing in clearly different directions, and an async connection to them.

    The chunks are written with the blocking connection and committed, so the second, async
    connection (the kind the API uses) can see them.
    """
    db_connection.execute("DROP TABLE IF EXISTS chunks, embedding_cache")
    apply_schema(db_connection, dimensions=3)
    replace_chunks(
        db_connection,
        VERSION,
        [chunk(0, "about yaml"), chunk(1, "about logging"), chunk(2, "about actuator")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    db_connection.commit()
    async with await psycopg.AsyncConnection.connect(test_database_url) as connection:
        yield connection


@pytest.mark.anyio
async def test_returns_the_nearest_chunks_first_with_their_sources(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    embedder = FakeEmbedder([0.9, 0.3, 0.0])  # mostly "yaml", a little "logging"

    results = await retrieve_by_vector(
        corpus, embedder, "How do I load YAML?", corpus_version=VERSION, k=2
    )

    assert [r.content for r in results] == ["about yaml", "about logging"]
    first = results[0]
    assert isinstance(first, RetrievedChunk)
    assert first.source_url == URL + "features/yaml.html"
    assert first.heading_path == ("Externalized Configuration", "Section 0")
    assert first.score > results[1].score
    assert 0.9 < first.score <= 1.0  # cosine similarity of [0.9, 0.3, 0] and [1, 0, 0]


@pytest.mark.anyio
async def test_the_question_is_embedded_once(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    embedder = FakeEmbedder([1.0, 0.0, 0.0])

    await retrieve_by_vector(corpus, embedder, "How do I load YAML?", corpus_version=VERSION, k=1)

    assert embedder.questions == ["How do I load YAML?"]


@pytest.mark.anyio
async def test_returns_all_chunks_when_k_is_larger_than_the_corpus(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    results = await retrieve_by_vector(
        corpus, FakeEmbedder([1.0, 0.0, 0.0]), "anything", corpus_version=VERSION, k=10
    )

    assert len(results) == 3


@pytest.mark.anyio
async def test_only_the_requested_corpus_version_is_searched(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    results = await retrieve_by_vector(
        corpus, FakeEmbedder([1.0, 0.0, 0.0]), "anything", corpus_version="v9.9.9", k=5
    )

    assert results == []


@pytest.mark.anyio
async def test_empty_question_is_rejected(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    with pytest.raises(ValueError, match="question"):
        await retrieve_by_vector(
            corpus, FakeEmbedder([1.0, 0.0, 0.0]), "   ", corpus_version=VERSION
        )
