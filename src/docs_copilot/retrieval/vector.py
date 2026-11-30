"""Vector retrieval: embed the question and take the k chunks with the closest vectors.

"Closest" is cosine distance, pgvector's `<=>` operator: 0 means the same direction, 2 the
opposite. The result reports similarity (1 - distance), so higher is better. Sorting by the
same `<=>` expression that the HNSW index was built for lets Postgres use that index.
"""

from dataclasses import dataclass

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.db import vector_literal
from docs_copilot.embeddings import Embedder, InputType


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    source_path: str
    source_url: str
    heading_path: tuple[str, ...]
    content: str
    score: float  # cosine similarity to the question, higher is more similar


NEAREST_CHUNKS_SQL = """
    SELECT id, source_path, source_url, heading_path, content,
           1 - (embedding <=> %(query)s::vector) AS score
    FROM chunks
    WHERE corpus_version = %(corpus_version)s
    ORDER BY embedding <=> %(query)s::vector
    LIMIT %(k)s
"""


def retrieve_by_vector(
    connection: psycopg.Connection[TupleRow],
    embedder: Embedder,
    question: str,
    *,
    corpus_version: str,
    k: int = 5,
) -> list[RetrievedChunk]:
    """The k chunks of one corpus version whose vectors are closest to the question's."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if k <= 0:
        raise ValueError("k must be positive")

    # Questions are embedded as queries: Voyage builds a slightly different vector for a
    # question than for a stored document, which helps them meet in the same space.
    [query_vector] = embedder.embed([question], InputType.QUERY)
    rows = connection.execute(
        NEAREST_CHUNKS_SQL,
        {"query": vector_literal(query_vector), "corpus_version": corpus_version, "k": k},
    ).fetchall()
    return [
        RetrievedChunk(
            chunk_id=int(chunk_id),
            source_path=str(source_path),
            source_url=str(source_url),
            heading_path=tuple(heading_path),
            content=str(content),
            score=float(score),
        )
        for chunk_id, source_path, source_url, heading_path, content, score in rows
    ]
