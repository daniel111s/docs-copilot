"""Database connection and schema.

The database holds derived data only: everything in it can be rebuilt from the downloaded docs
by running the ingestion again. That is why the schema is one idempotent script plus a reset
option, and not a migration framework.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from psycopg.rows import TupleRow

# One row per chunk of documentation text.
#   source_path   page path below the docs root, e.g. 'features/external-config.html'
#   source_url    full URL of the page, so a citation can link to the official docs
#   heading_path  the headings above the chunk, outermost first, used for citations
#   position      order of the chunk inside its file, starting at 0
#   content_tsv   full-text index data, kept in sync by Postgres itself (generated column)
# The vector column for embeddings is added later, when the embedding model (and so the vector
# size) is chosen.
SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id             bigserial PRIMARY KEY,
    corpus_version text      NOT NULL,
    source_path    text      NOT NULL,
    source_url     text      NOT NULL,
    heading_path   text[]    NOT NULL,
    position       integer   NOT NULL,
    content        text      NOT NULL,
    token_count    integer   NOT NULL,
    content_tsv    tsvector  GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (corpus_version, source_path, position)
);

CREATE INDEX IF NOT EXISTS chunks_content_tsv_idx ON chunks USING GIN (content_tsv);
"""


def connect(database_url: str) -> psycopg.Connection[TupleRow]:
    """Open a blocking connection. Use it in a `with` block so it is closed afterwards."""
    return psycopg.connect(database_url)


def apply_schema(connection: psycopg.Connection[TupleRow], *, reset: bool = False) -> None:
    """Create the schema if it is missing. With reset=True, drop the chunks table first.

    Everything runs in one transaction, so a failure leaves the database as it was.
    """
    with connection.transaction():
        if reset:
            connection.execute("DROP TABLE IF EXISTS chunks")
        connection.execute(SCHEMA_SQL)


@dataclass(frozen=True)
class ChunkRecord:
    """One row of the chunks table, without the corpus version (passed separately)."""

    source_path: str
    source_url: str
    heading_path: tuple[str, ...]
    position: int
    content: str
    token_count: int


INSERT_CHUNK_SQL = """
    INSERT INTO chunks (corpus_version, source_path, source_url, heading_path, position,
                        content, token_count)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


def replace_chunks(
    connection: psycopg.Connection[TupleRow],
    corpus_version: str,
    records: Sequence[ChunkRecord],
) -> int:
    """Replace all chunks of one corpus version with `records` and return how many were written.

    Delete and insert run in one transaction: if anything fails, the previous chunks stay.
    Running it twice with the same input gives the same table, so ingestion can be repeated.
    """
    rows = [
        (
            corpus_version,
            record.source_path,
            record.source_url,
            list(record.heading_path),  # psycopg sends a list as a Postgres array
            record.position,
            record.content,
            record.token_count,
        )
        for record in records
    ]
    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute("DELETE FROM chunks WHERE corpus_version = %s", (corpus_version,))
        cursor.executemany(INSERT_CHUNK_SQL, rows)
    return len(rows)
