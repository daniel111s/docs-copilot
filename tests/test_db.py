import psycopg
import pytest
from psycopg import errors
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks

pytestmark = pytest.mark.integration

PAGE = "features/external-config.html"
URL = f"https://docs.spring.io/spring-boot/3.5/reference/{PAGE}"

INSERT_CHUNK = """
    INSERT INTO chunks (corpus_version, source_path, source_url, heading_path, position,
                        content, token_count)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


def insert_chunk(
    connection: psycopg.Connection[TupleRow],
    *,
    source_path: str = PAGE,
    position: int = 0,
    content: str = "Spring Boot lets you externalize your configuration.",
) -> None:
    connection.execute(
        INSERT_CHUNK,
        ("v3.5.16", source_path, URL, ["Externalized Configuration"], position, content, 8),
    )


def record(position: int, content: str = "text") -> ChunkRecord:
    return ChunkRecord(
        source_path=PAGE,
        source_url=URL,
        heading_path=("Externalized Configuration", "Profile Specific Files"),
        position=position,
        content=content,
        token_count=1,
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


def test_replace_chunks_writes_every_field(db_connection: psycopg.Connection[TupleRow]) -> None:
    apply_schema(db_connection, reset=True)

    written = replace_chunks(db_connection, "v3.5.16", [record(0, "first"), record(1, "second")])

    rows = db_connection.execute(
        "SELECT corpus_version, source_path, source_url, heading_path, position, content,"
        " token_count FROM chunks ORDER BY position"
    ).fetchall()
    assert written == 2
    assert rows[0] == (
        "v3.5.16",
        PAGE,
        URL,
        ["Externalized Configuration", "Profile Specific Files"],
        0,
        "first",
        1,
    )
    assert rows[1][5] == "second"


def test_replace_chunks_twice_does_not_duplicate_rows(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    apply_schema(db_connection, reset=True)

    replace_chunks(db_connection, "v3.5.16", [record(0), record(1)])
    replace_chunks(db_connection, "v3.5.16", [record(0), record(1)])

    assert count_chunks(db_connection) == 2


def test_replace_chunks_keeps_other_corpus_versions(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    apply_schema(db_connection, reset=True)
    replace_chunks(db_connection, "v3.5.15", [record(0)])

    replace_chunks(db_connection, "v3.5.16", [record(0)])

    assert count_chunks(db_connection) == 2


def test_failed_replace_keeps_the_previous_chunks(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    apply_schema(db_connection, reset=True)
    replace_chunks(db_connection, "v3.5.16", [record(0, "old")])

    # Two chunks with the same position break the UNIQUE constraint half way through.
    with pytest.raises(errors.UniqueViolation):
        replace_chunks(db_connection, "v3.5.16", [record(0, "new"), record(0, "new")])

    row = db_connection.execute("SELECT content FROM chunks").fetchone()
    assert row == ("old",)
