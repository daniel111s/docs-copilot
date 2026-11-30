"""Full-text source search for writing the golden set, on a real Postgres."""

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
from evals.find_sources import SourceHit, find_sources, format_hits

pytestmark = pytest.mark.integration

VERSION = "v3.5.16"
URL = "https://docs.spring.io/spring-boot/3.5/reference/"


def chunk(position: int, page: str, heading_path: tuple[str, ...], content: str) -> ChunkRecord:
    return ChunkRecord(page, URL + page, heading_path, position, content, 10)


@pytest.fixture
def corpus(db_connection: psycopg.Connection[TupleRow]) -> psycopg.Connection[TupleRow]:
    db_connection.execute("DROP TABLE IF EXISTS chunks, embedding_cache")
    apply_schema(db_connection, dimensions=3)
    replace_chunks(
        db_connection,
        VERSION,
        [
            chunk(
                0,
                "web/servlet.html",
                ("Servlet Web Applications",),
                "## Embedded Servlet Container Support\n\nText.\n\n"
                "### Customizing Embedded Servlet Containers\n\nSet the server.port property.",
            ),
            chunk(1, "features/logging.html", ("Logging",), "Set logging.level.root to DEBUG."),
            chunk(2, "features/yaml.html", ("YAML",), "YAML files and the port of the server."),
        ],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    return db_connection


def test_finds_chunks_with_the_words_best_match_first(
    corpus: psycopg.Connection[TupleRow],
) -> None:
    hits = find_sources(corpus, "server.port property", corpus_version=VERSION, limit=5)

    assert [hit.page for hit in hits] == ["web/servlet.html"]
    hit = hits[0]
    assert hit.heading_path == ("Servlet Web Applications",)
    # The headings inside the chunk text are the precise candidates for expected_sources.
    assert hit.headings_inside == (
        "Embedded Servlet Container Support",
        "Customizing Embedded Servlet Containers",
    )
    assert "**server.port**" in hit.snippet


def test_only_the_requested_corpus_version_is_searched(
    corpus: psycopg.Connection[TupleRow],
) -> None:
    assert find_sources(corpus, "logging", corpus_version="v9.9.9", limit=5) == []


def test_limit_caps_the_number_of_hits(corpus: psycopg.Connection[TupleRow]) -> None:
    hits = find_sources(corpus, "property OR debug OR yaml", corpus_version=VERSION, limit=2)

    assert len(hits) == 2


def test_printed_hits_show_page_headings_and_snippet() -> None:
    hit = SourceHit("web/servlet.html", ("Servlet",), ("Customizing",), "set **server.port**", 0.5)

    printed = format_hits([hit])

    assert "web/servlet.html" in printed
    assert "Servlet" in printed and "Customizing" in printed
    assert "set **server.port**" in printed


def test_a_dotted_property_name_is_one_word_for_full_text_search(
    corpus: psycopg.Connection[TupleRow],
) -> None:
    # Postgres' parser keeps "server.port" as one token, so the word "server" alone does not
    # find it. Worth knowing for the hybrid retrieval later.
    pages = [hit.page for hit in find_sources(corpus, "server", corpus_version=VERSION, limit=5)]

    assert pages == ["features/yaml.html"]
