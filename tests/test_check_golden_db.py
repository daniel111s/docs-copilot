"""Reading the ingested chunks for check_golden --db, on a real Postgres."""

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
from evals.check_golden import load_chunks

pytestmark = pytest.mark.integration

URL = "https://docs.spring.io/spring-boot/3.5/reference/web/a.html"


def test_chunks_of_the_requested_version_are_loaded(
    db_connection: psycopg.Connection[TupleRow],
) -> None:
    db_connection.execute("DROP TABLE IF EXISTS chunks, embedding_cache")
    apply_schema(db_connection, dimensions=3)
    record = ChunkRecord("web/a.html", URL, ("Page A", "Section B"), 0, "## Section B\n\nText.", 5)
    replace_chunks(db_connection, "v1", [record], [[1.0, 0.0, 0.0]])
    replace_chunks(db_connection, "v2", [record], [[1.0, 0.0, 0.0]])

    chunks = load_chunks(db_connection, "v1")

    assert len(chunks) == 1
    assert chunks[0].source_path == "web/a.html"
    assert chunks[0].heading_path == ("Page A", "Section B")
    assert chunks[0].content == "## Section B\n\nText."
