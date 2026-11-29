import psycopg
import pytest
from psycopg import errors
from psycopg.rows import TupleRow

from docs_copilot.db import apply_schema

pytestmark = pytest.mark.integration

INSERT_CHUNK = """
    INSERT INTO chunks (corpus_version, source_path, heading_path, position, content, token_count)
    VALUES (%s, %s, %s, %s, %s, %s)
"""


def insert_chunk(
    connection: psycopg.Connection[TupleRow],
    *,
    source_path: str = "features/external-config.adoc",
    position: int = 0,
    content: str = "Spring Boot lets you externalize your configuration.",
) -> None:
    connection.execute(
        INSERT_CHUNK,
        ("v3.5.16", source_path, ["Externalized Configuration"], position, content, 8),
    )


def count_chunks(connection: psycopg.Connection[TupleRow]) -> int:
    row = connection.execute("SELECT count(*) FROM chunks").fetchone()
    assert row is not None
    return int(row[0])


def test_schema_creates_chunks_table_and_vector_extension(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    apply_schema(db_connection, reset=True)

    table = db_connection.execute("SELECT to_regclass('chunks')").fetchone()
    extension = db_connection.execute(
        "SELECT extname FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()

    assert table is not None and table[0] == "chunks"
    assert extension is not None


def test_applying_schema_twice_keeps_existing_rows(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    apply_schema(db_connection, reset=True)
    insert_chunk(db_connection)

    apply_schema(db_connection)

    assert count_chunks(db_connection) == 1


def test_reset_removes_existing_rows(db_connection: psycopg.Connection[TupleRow]) -> None:
    apply_schema(db_connection, reset=True)
    insert_chunk(db_connection)

    apply_schema(db_connection, reset=True)

    assert count_chunks(db_connection) == 0


def test_full_text_search_matches_word_forms(db_connection: psycopg.Connection[TupleRow]) -> None:
    apply_schema(db_connection, reset=True)
    insert_chunk(db_connection, content="Spring Boot lets you externalize your configuration.")

    # 'configure' and 'configuration' share one stem in the english text search configuration.
    hits = db_connection.execute(
        "SELECT count(*) FROM chunks WHERE content_tsv @@ websearch_to_tsquery('english', %s)",
        ("configure",),
    ).fetchone()

    assert hits is not None and hits[0] == 1


def test_same_position_in_same_file_is_rejected(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    apply_schema(db_connection, reset=True)
    insert_chunk(db_connection, position=0)

    with pytest.raises(errors.UniqueViolation):
        insert_chunk(db_connection, position=0)
