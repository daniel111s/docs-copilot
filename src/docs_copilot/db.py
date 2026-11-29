"""Database connection and schema.

The database holds derived data only: everything in it can be rebuilt from the downloaded docs
by running the ingestion again. That is why the schema is one idempotent script plus a reset
option, and not a migration framework.
"""

import psycopg
from psycopg.rows import TupleRow

# One row per chunk of documentation text.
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
