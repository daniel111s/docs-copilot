"""Database tests. Vectors have 3 dimensions here so the numbers stay readable."""

import psycopg
import pytest
from psycopg import errors
from psycopg.rows import TupleRow

from docs_copilot.db import (
    ChunkRecord,
    apply_schema,
    content_hash,
    load_cached_embeddings,
    replace_chunks,
    save_cached_embeddings,
)

pytestmark = pytest.mark.integration

DIMS = 3
MODEL = "voyage-4-lite"
PAGE = "features/external-config.html"
URL = f"https://docs.spring.io/spring-boot/3.5/reference/{PAGE}"


def record(position: int, content: str = "text") -> ChunkRecord:
    return ChunkRecord(
        source_path=PAGE,
        source_url=URL,
        heading_path=("Externalized Configuration", "Profile Specific Files"),
        position=position,
        content=content,
        token_count=1,
    )


def write(
    connection: psycopg.Connection[TupleRow],
    records: list[ChunkRecord],
    *,
    version: str = "v3.5.16",
) -> int:
    """Write records, each with a simple vector based on its position."""
    vectors = [[1.0, float(r.position), 0.5] for r in records]
    return replace_chunks(connection, version, records, vectors)


def count_chunks(connection: psycopg.Connection[TupleRow]) -> int:
    row = connection.execute("SELECT count(*) FROM chunks").fetchone()
    assert row is not None
    return int(row[0])


def fresh_schema(connection: psycopg.Connection[TupleRow]) -> None:
    connection.execute("DROP TABLE IF EXISTS embedding_cache")
    apply_schema(connection, dimensions=DIMS, reset=True)


# Schema


def test_schema_creates_tables_vector_column_and_indexes(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)

    column = db_connection.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
        " WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()
    indexes = {
        name: definition
        for name, definition in db_connection.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'"
        ).fetchall()
    }
    cache = db_connection.execute("SELECT to_regclass('embedding_cache')").fetchone()

    assert column == ("vector(3)",)
    assert "USING hnsw (embedding vector_cosine_ops)" in indexes["chunks_embedding_hnsw_idx"]
    assert "USING gin (content_tsv)" in indexes["chunks_content_tsv_idx"]
    assert cache is not None and cache[0] == "embedding_cache"


def test_applying_schema_twice_keeps_existing_rows(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)
    write(db_connection, [record(0)])

    apply_schema(db_connection, dimensions=DIMS)

    assert count_chunks(db_connection) == 1


def test_reset_removes_chunks_but_keeps_the_embedding_cache(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)
    write(db_connection, [record(0)])
    save_cached_embeddings(db_connection, {"abc": [0.1, 0.2, 0.3]}, model=MODEL, dimensions=DIMS)

    apply_schema(db_connection, dimensions=DIMS, reset=True)

    assert count_chunks(db_connection) == 0
    assert load_cached_embeddings(db_connection, ["abc"], model=MODEL, dimensions=DIMS) == {
        "abc": [0.1, 0.2, 0.3]
    }


def test_full_text_search_matches_word_forms(db_connection: psycopg.Connection[TupleRow]) -> None:
    fresh_schema(db_connection)
    write(db_connection, [record(0, "Spring Boot lets you externalize your configuration.")])

    # 'configure' and 'configuration' share one stem in the english text search configuration.
    hits = db_connection.execute(
        "SELECT count(*) FROM chunks WHERE content_tsv @@ websearch_to_tsquery('english', %s)",
        ("configure",),
    ).fetchone()

    assert hits is not None and hits[0] == 1


def test_nearest_chunk_by_cosine_distance(db_connection: psycopg.Connection[TupleRow]) -> None:
    fresh_schema(db_connection)
    records = [record(0, "about yaml"), record(1, "about logging")]
    replace_chunks(db_connection, "v3.5.16", records, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    # <=> is pgvector's cosine distance operator: smaller means more similar.
    nearest = db_connection.execute(
        "SELECT content FROM chunks ORDER BY embedding <=> %s::vector LIMIT 1",
        ("[0.9, 0.1, 0.0]",),
    ).fetchone()

    assert nearest == ("about yaml",)


# Writing chunks


def test_replace_chunks_writes_every_field(db_connection: psycopg.Connection[TupleRow]) -> None:
    fresh_schema(db_connection)

    written = replace_chunks(db_connection, "v3.5.16", [record(0, "first")], [[0.25, -0.5, 1.0]])

    row = db_connection.execute(
        "SELECT corpus_version, source_path, source_url, heading_path, position, content,"
        " token_count, content_sha256, embedding::text FROM chunks"
    ).fetchone()
    assert written == 1
    assert row == (
        "v3.5.16",
        PAGE,
        URL,
        ["Externalized Configuration", "Profile Specific Files"],
        0,
        "first",
        1,
        content_hash("first"),
        "[0.25,-0.5,1]",
    )


def test_every_chunk_needs_exactly_one_vector(db_connection: psycopg.Connection[TupleRow]) -> None:
    fresh_schema(db_connection)

    with pytest.raises(ValueError, match="2 chunks and 1 vectors"):
        replace_chunks(db_connection, "v3.5.16", [record(0), record(1)], [[1.0, 0.0, 0.0]])


def test_vector_of_the_wrong_size_is_rejected_by_postgres(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)

    with pytest.raises(errors.DataException):
        replace_chunks(db_connection, "v3.5.16", [record(0)], [[1.0, 0.0]])


def test_replace_chunks_twice_does_not_duplicate_rows(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)

    write(db_connection, [record(0), record(1)])
    write(db_connection, [record(0), record(1)])

    assert count_chunks(db_connection) == 2


def test_replace_chunks_keeps_other_corpus_versions(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)
    write(db_connection, [record(0)], version="v3.5.15")

    write(db_connection, [record(0)], version="v3.5.16")

    assert count_chunks(db_connection) == 2


def test_failed_replace_keeps_the_previous_chunks(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)
    write(db_connection, [record(0, "old")])

    # Two chunks with the same position break the UNIQUE constraint half way through.
    with pytest.raises(errors.UniqueViolation):
        write(db_connection, [record(0, "new"), record(0, "new")])

    row = db_connection.execute("SELECT content FROM chunks").fetchone()
    assert row == ("old",)


# Embedding cache


def test_cache_returns_only_vectors_of_the_same_model_and_size(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)
    save_cached_embeddings(db_connection, {"abc": [0.1, 0.2, 0.3]}, model=MODEL, dimensions=DIMS)

    same = load_cached_embeddings(db_connection, ["abc", "missing"], model=MODEL, dimensions=DIMS)
    other_model = load_cached_embeddings(db_connection, ["abc"], model="other", dimensions=DIMS)
    other_size = load_cached_embeddings(db_connection, ["abc"], model=MODEL, dimensions=1024)

    assert same == {"abc": [0.1, 0.2, 0.3]}
    assert other_model == {}
    assert other_size == {}


def test_saving_the_same_vector_twice_is_harmless(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    fresh_schema(db_connection)

    save_cached_embeddings(db_connection, {"abc": [0.1, 0.2, 0.3]}, model=MODEL, dimensions=DIMS)
    save_cached_embeddings(db_connection, {"abc": [0.1, 0.2, 0.3]}, model=MODEL, dimensions=DIMS)

    row = db_connection.execute("SELECT count(*) FROM embedding_cache").fetchone()
    assert row == (1,)


def test_content_hash_is_the_sha256_of_the_text() -> None:
    assert content_hash("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
