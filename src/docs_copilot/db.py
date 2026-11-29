"""Database connection, schema, chunk writes and the embedding cache.

The chunks table holds derived data only: it can be rebuilt from the downloaded docs by running
the ingestion again. That is why the schema is one idempotent script plus a reset option, and not
a migration framework. The embedding cache is different: it holds paid-for (or rate-limited) API
results, so a reset keeps it.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import psycopg
from psycopg import sql
from psycopg.rows import TupleRow

# chunks: one row per chunk of documentation text.
#   source_path     page path below the docs root, e.g. 'features/external-config.html'
#   source_url      full URL of the page, so a citation can link to the official docs
#   heading_path    the headings above the chunk, outermost first, used for citations
#   position        order of the chunk inside its file, starting at 0
#   content_sha256  hash of content, the key into the embedding cache
#   embedding       vector from the embedding model; the size is fixed per column ({dimensions})
#   content_tsv     full-text index data, kept in sync by Postgres itself (generated column)
#
# embedding_cache: vectors already computed, keyed by text hash, model and vector size.
#   The vector column has no fixed size, so a different model or size can share the table.
#
# Indexes: GIN for full-text search, HNSW for approximate nearest-neighbour search on cosine
# distance (the operator <=>), which keeps vector search fast as the table grows.
SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id             bigserial PRIMARY KEY,
    corpus_version text        NOT NULL,
    source_path    text        NOT NULL,
    source_url     text        NOT NULL,
    heading_path   text[]      NOT NULL,
    position       integer     NOT NULL,
    content        text        NOT NULL,
    token_count    integer     NOT NULL,
    content_sha256 text        NOT NULL,
    embedding      vector({dimensions}) NOT NULL,
    content_tsv    tsvector    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (corpus_version, source_path, position)
);

CREATE INDEX IF NOT EXISTS chunks_content_tsv_idx ON chunks USING GIN (content_tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS embedding_cache (
    content_sha256 text        NOT NULL,
    model          text        NOT NULL,
    dimensions     integer     NOT NULL,
    embedding      vector      NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (content_sha256, model, dimensions)
);
"""


def connect(database_url: str) -> psycopg.Connection[TupleRow]:
    """Open a blocking connection. Use it in a `with` block so it is closed afterwards."""
    return psycopg.connect(database_url)


def apply_schema(
    connection: psycopg.Connection[TupleRow], *, dimensions: int, reset: bool = False
) -> None:
    """Create the schema if it is missing. With reset=True, drop the chunks table first.

    The embedding cache is never dropped here. Everything runs in one transaction, so a failure
    leaves the database as it was.
    """
    # The vector size is part of the column type, so it cannot be a query parameter.
    # sql.Literal renders the integer safely into the statement.
    schema = sql.SQL(SCHEMA_SQL).format(dimensions=sql.Literal(dimensions))
    with connection.transaction():
        if reset:
            connection.execute("DROP TABLE IF EXISTS chunks")
        connection.execute(schema)


@dataclass(frozen=True)
class ChunkRecord:
    """One row of the chunks table, without the corpus version and vector (passed separately)."""

    source_path: str
    source_url: str
    heading_path: tuple[str, ...]
    position: int
    content: str
    token_count: int


def content_hash(text: str) -> str:
    """SHA-256 of a chunk's text: the same text always gets the same cache key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_literal(values: Sequence[float]) -> str:
    """'[0.1,0.2,...]', the text form pgvector reads, so no extra pgvector Python package."""
    return "[" + ",".join(repr(float(value)) for value in values) + "]"


INSERT_CHUNK_SQL = """
    INSERT INTO chunks (corpus_version, source_path, source_url, heading_path, position,
                        content, token_count, content_sha256, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
"""


def replace_chunks(
    connection: psycopg.Connection[TupleRow],
    corpus_version: str,
    records: Sequence[ChunkRecord],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Replace all chunks of one corpus version and return how many were written.

    embeddings[i] is the vector of records[i]. Delete and insert run in one transaction: if
    anything fails, the previous chunks stay. Running it twice with the same input gives the
    same table, so ingestion can be repeated.
    """
    if len(records) != len(embeddings):
        raise ValueError(f"got {len(records)} chunks and {len(embeddings)} vectors")
    rows = [
        (
            corpus_version,
            record.source_path,
            record.source_url,
            list(record.heading_path),  # psycopg sends a list as a Postgres array
            record.position,
            record.content,
            record.token_count,
            content_hash(record.content),
            vector_literal(embedding),
        )
        for record, embedding in zip(records, embeddings, strict=True)
    ]
    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute("DELETE FROM chunks WHERE corpus_version = %s", (corpus_version,))
        cursor.executemany(INSERT_CHUNK_SQL, rows)
    return len(rows)


def load_cached_embeddings(
    connection: psycopg.Connection[TupleRow],
    hashes: Sequence[str],
    *,
    model: str,
    dimensions: int,
) -> dict[str, list[float]]:
    """Vectors already computed for these text hashes with this model and size."""
    rows = connection.execute(
        "SELECT content_sha256, embedding::text FROM embedding_cache"
        " WHERE content_sha256 = ANY(%s) AND model = %s AND dimensions = %s",
        (list(hashes), model, dimensions),
    ).fetchall()
    # pgvector's text form '[0.1,0.2]' is valid JSON, so json.loads turns it into floats.
    return {str(text_hash): json.loads(vector) for text_hash, vector in rows}


def save_cached_embeddings(
    connection: psycopg.Connection[TupleRow],
    vectors: Mapping[str, Sequence[float]],
    *,
    model: str,
    dimensions: int,
) -> None:
    """Store new vectors. A vector already in the cache is left as it is."""
    rows = [
        (text_hash, model, dimensions, vector_literal(vector))
        for text_hash, vector in vectors.items()
    ]
    with connection.transaction(), connection.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO embedding_cache (content_sha256, model, dimensions, embedding)"
            " VALUES (%s, %s, %s, %s::vector) ON CONFLICT DO NOTHING",
            rows,
        )
