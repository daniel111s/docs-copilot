"""Vector retrieval tests on a real Postgres with tiny 3-number vectors."""

from collections.abc import Sequence

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
from docs_copilot.embeddings import InputType
from docs_copilot.retrieval.vector import RetrievedChunk, retrieve_by_vector

pytestmark = pytest.mark.integration

VERSION = "v3.5.16"
URL = "https://docs.spring.io/spring-boot/3.5/reference/"


class FakeEmbedder:
    """Returns a fixed vector for the question and remembers how it was called."""

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[tuple[list[str], InputType]] = []

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[list[float]]:
        self.calls.append((list(texts), input_type))
        return [self.vector for _ in texts]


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
def corpus(db_connection: psycopg.Connection[TupleRow]) -> psycopg.Connection[TupleRow]:
    """Three chunks pointing in clearly different directions."""
    db_connection.execute("DROP TABLE IF EXISTS chunks, embedding_cache")
    apply_schema(db_connection, dimensions=3)
    replace_chunks(
        db_connection,
        VERSION,
        [chunk(0, "about yaml"), chunk(1, "about logging"), chunk(2, "about actuator")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    return db_connection


def test_returns_the_nearest_chunks_first_with_their_sources(
    corpus: psycopg.Connection[TupleRow],
) -> None:
    embedder = FakeEmbedder([0.9, 0.3, 0.0])  # mostly "yaml", a little "logging"

    results = retrieve_by_vector(
        corpus, embedder, "How do I load YAML?", corpus_version=VERSION, k=2
    )

    assert [r.content for r in results] == ["about yaml", "about logging"]
    first = results[0]
    assert isinstance(first, RetrievedChunk)
    assert first.source_url == URL + "features/yaml.html"
    assert first.heading_path == ("Externalized Configuration", "Section 0")
    assert first.score > results[1].score
    assert 0.9 < first.score <= 1.0  # cosine similarity of [0.9, 0.3, 0] and [1, 0, 0]


def test_question_is_embedded_as_a_query(corpus: psycopg.Connection[TupleRow]) -> None:
    embedder = FakeEmbedder([1.0, 0.0, 0.0])

    retrieve_by_vector(corpus, embedder, "How do I load YAML?", corpus_version=VERSION, k=1)

    assert embedder.calls == [(["How do I load YAML?"], InputType.QUERY)]


def test_returns_all_chunks_when_k_is_larger_than_the_corpus(
    corpus: psycopg.Connection[TupleRow],
) -> None:
    results = retrieve_by_vector(
        corpus, FakeEmbedder([1.0, 0.0, 0.0]), "anything", corpus_version=VERSION, k=10
    )

    assert len(results) == 3


def test_only_the_requested_corpus_version_is_searched(
    corpus: psycopg.Connection[TupleRow],
) -> None:
    results = retrieve_by_vector(
        corpus, FakeEmbedder([1.0, 0.0, 0.0]), "anything", corpus_version="v9.9.9", k=5
    )

    assert results == []


def test_empty_question_is_rejected(corpus: psycopg.Connection[TupleRow]) -> None:
    with pytest.raises(ValueError, match="question"):
        retrieve_by_vector(corpus, FakeEmbedder([1.0, 0.0, 0.0]), "   ", corpus_version=VERSION)
