"""Hybrid retrieval and variant selection on a real Postgres with tiny 3-number vectors."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import replace

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.config import RetrievalVariant
from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
from docs_copilot.retrieval.hybrid import retrieve_hybrid
from docs_copilot.retrieval.variants import retrieve_with_variant
from docs_copilot.retrieval.vector import RetrievedChunk

pytestmark = pytest.mark.integration

VERSION = "v3.5.16"
URL = "https://docs.spring.io/spring-boot/3.5/reference/"
QUESTION = "redis host"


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


# The question's vector is closest to "yaml", then "redis", then "actuator", but only the
# "redis" chunk shares words with the question.
QUESTION_VECTOR = [0.9, 0.5, 0.0]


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
    replace_chunks(
        db_connection,
        VERSION,
        [chunk(0, "about yaml"), chunk(1, "set the redis host"), chunk(2, "about actuator")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    db_connection.commit()
    async with await psycopg.AsyncConnection.connect(test_database_url) as connection:
        yield connection


@pytest.mark.anyio
async def test_the_chunk_both_searches_find_comes_first(
    corpus: psycopg.AsyncConnection[TupleRow],
) -> None:
    results = await retrieve_hybrid(
        corpus, FakeEmbedder(QUESTION_VECTOR), QUESTION, corpus_version=VERSION, k=3
    )

    # Vector alone ranks "yaml" first; full-text adds a second vote for "redis".
    assert [r.content for r in results] == ["set the redis host", "about yaml", "about actuator"]
    # The score is the RRF score: 1/62 + 1/61 for "redis", second in vector and first in text.
    assert results[0].score == pytest.approx(1 / 62 + 1 / 61)


@pytest.mark.anyio
async def test_k_limits_the_fused_results(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    results = await retrieve_hybrid(
        corpus, FakeEmbedder(QUESTION_VECTOR), QUESTION, corpus_version=VERSION, k=1
    )

    assert [r.content for r in results] == ["set the redis host"]


@pytest.mark.anyio
async def test_the_question_is_embedded_once(corpus: psycopg.AsyncConnection[TupleRow]) -> None:
    embedder = FakeEmbedder(QUESTION_VECTOR)

    await retrieve_hybrid(corpus, embedder, QUESTION, corpus_version=VERSION, k=3)

    assert embedder.questions == [QUESTION]


class FakeReranker:
    """Puts the chunk that mentions "actuator" first, keeps the rest in order, and remembers
    which candidates it was given."""

    def __init__(self) -> None:
        self.candidates: list[list[str]] = []

    async def rerank(
        self, question: str, chunks: Sequence[RetrievedChunk], *, k: int
    ) -> list[RetrievedChunk]:
        self.candidates.append([c.content for c in chunks])
        best = [c for c in chunks if "actuator" in c.content]
        rest = [c for c in chunks if "actuator" not in c.content]
        return [replace(c, score=1.0) for c in best + rest][:k]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("variant", "first"),
    [
        ("vector", "about yaml"),
        ("hybrid", "set the redis host"),
        ("vector_rerank", "about actuator"),
        ("hybrid_rerank", "about actuator"),
    ],
)
async def test_the_variant_picks_the_retrieval(
    corpus: psycopg.AsyncConnection[TupleRow], variant: RetrievalVariant, first: str
) -> None:
    results = await retrieve_with_variant(
        variant,
        corpus,
        FakeEmbedder(QUESTION_VECTOR),
        FakeReranker(),
        QUESTION,
        corpus_version=VERSION,
        k=2,
    )

    assert results[0].content == first


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("variant", "pool"),
    [
        # Vector order: closest to the question vector first.
        ("vector_rerank", ["about yaml", "set the redis host", "about actuator"]),
        # Hybrid order: the RRF order from the test above.
        ("hybrid_rerank", ["set the redis host", "about yaml", "about actuator"]),
    ],
)
async def test_the_reranker_gets_the_whole_candidate_pool_not_only_k(
    corpus: psycopg.AsyncConnection[TupleRow], variant: RetrievalVariant, pool: list[str]
) -> None:
    reranker = FakeReranker()

    results = await retrieve_with_variant(
        variant,
        corpus,
        FakeEmbedder(QUESTION_VECTOR),
        reranker,
        QUESTION,
        corpus_version=VERSION,
        k=1,
    )

    assert reranker.candidates == [pool]
    assert [r.content for r in results] == ["about actuator"]


@pytest.mark.anyio
@pytest.mark.parametrize("variant", ["vector", "hybrid"])
async def test_variants_without_rerank_do_not_call_the_reranker(
    corpus: psycopg.AsyncConnection[TupleRow], variant: RetrievalVariant
) -> None:
    reranker = FakeReranker()

    await retrieve_with_variant(
        variant,
        corpus,
        FakeEmbedder(QUESTION_VECTOR),
        reranker,
        QUESTION,
        corpus_version=VERSION,
        k=2,
    )

    assert reranker.candidates == []
