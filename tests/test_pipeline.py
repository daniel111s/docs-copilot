"""Ingestion pipeline tests: manifest checks and the path from HTML files to chunk records."""

import json
from collections.abc import Sequence
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema
from docs_copilot.embeddings import InputType
from docs_copilot.ingest.download import MANIFEST_FILE, UnsafePathError, sha256_of
from docs_copilot.ingest.pipeline import (
    ManifestError,
    build_records,
    embed_with_cache,
    ingest,
    load_manifest,
    summarize,
)

VERSION = "v3.5.16"
REFERENCE = "https://docs.spring.io/spring-boot/3.5/reference/"


def count_words(text: str) -> int:
    return len(text.split())


CHUNKING = {
    "min_tokens": 400,
    "max_tokens": 800,
    "overlap_ratio": 0.1,
    "count_tokens": count_words,
}


def page_html(title: str, sections: list[tuple[str, str]]) -> str:
    body = "".join(
        f'<div class="sect1"><h2>{heading}</h2><div class="paragraph"><p>{text}</p></div></div>'
        for heading, text in sections
    )
    return f'<html><article class="doc"><h1 class="page">{title}</h1>{body}</article></html>'


def write_corpus(directory: Path, pages: dict[str, str], *, version: str = VERSION) -> None:
    """Write pages and a matching manifest, the same way the download script does."""
    entries = []
    for path, html in pages.items():
        file = directory / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(html, encoding="utf-8")
        entries.append({"url": REFERENCE + path, "path": path, "sha256": sha256_of(html)})
    manifest = {"spring_boot_version": version, "downloaded_at": "2026-11-29", "pages": entries}
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")


PAGES = {
    "web/servlet.html": page_html("Servlet Web Applications", [("Spring MVC", "MVC text.")]),
    "features/external-config.html": page_html(
        "Externalized Configuration",
        [("Command Line", "Command line text."), ("Random Values", "Random text.")],
    ),
}


def test_records_carry_page_path_url_and_heading_path(tmp_path: Path) -> None:
    write_corpus(tmp_path, PAGES)

    records = build_records(tmp_path, load_manifest(tmp_path, VERSION), **CHUNKING)

    first = records[0]
    assert first.source_path == "features/external-config.html"
    assert first.source_url == REFERENCE + "features/external-config.html"
    assert first.heading_path == ("Externalized Configuration", "Command Line")
    assert first.content == (
        "# Externalized Configuration\n\n## Command Line\n\nCommand line text."
    )


def test_token_counts_come_from_the_given_counter(tmp_path: Path) -> None:
    write_corpus(tmp_path, PAGES)

    records = build_records(tmp_path, load_manifest(tmp_path, VERSION), **CHUNKING)

    assert [r.token_count for r in records] == [count_words(r.content) for r in records]


def test_pages_are_processed_in_path_order_with_positions_per_page(tmp_path: Path) -> None:
    write_corpus(tmp_path, PAGES)

    records = build_records(tmp_path, load_manifest(tmp_path, VERSION), **CHUNKING)

    assert [(r.source_path, r.position) for r in records] == [
        ("features/external-config.html", 0),
        ("features/external-config.html", 1),
        ("web/servlet.html", 0),
    ]


def test_changed_file_is_rejected(tmp_path: Path) -> None:
    write_corpus(tmp_path, PAGES)
    (tmp_path / "web" / "servlet.html").write_text("edited by hand", encoding="utf-8")

    with pytest.raises(ManifestError, match="web/servlet.html"):
        build_records(tmp_path, load_manifest(tmp_path, VERSION), **CHUNKING)


def test_manifest_path_outside_the_corpus_is_rejected(tmp_path: Path) -> None:
    corpus = tmp_path / "raw"
    corpus.mkdir()
    write_corpus(corpus, PAGES)
    manifest = json.loads((corpus / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["pages"][0]["path"] = "../outside.html"
    (corpus / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(UnsafePathError):
        build_records(corpus, load_manifest(corpus, VERSION), **CHUNKING)


def test_missing_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="download"):
        load_manifest(tmp_path, VERSION)


def test_corpus_of_another_version_is_rejected(tmp_path: Path) -> None:
    write_corpus(tmp_path, PAGES, version="v3.5.15")

    with pytest.raises(ManifestError, match="v3.5.15"):
        load_manifest(tmp_path, VERSION)


def record(tokens: int) -> ChunkRecord:
    return ChunkRecord("p.html", "https://x/p.html", ("T",), 0, "text", tokens)


def test_summary_counts_chunks_outside_the_size_range() -> None:
    stats = summarize(
        [record(100), record(500), record(900)], pages=2, min_tokens=400, max_tokens=800
    )

    assert (stats.pages, stats.chunks) == (2, 3)
    assert (stats.min_tokens, stats.median_tokens, stats.max_tokens) == (100, 500, 900)
    assert (stats.below_min, stats.above_max) == (1, 1)


class FakeEmbedder:
    """Stands in for Voyage: a 3-number vector per text, and a record of every call."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(text)), 1.0, 0.5] for text in texts]


EMBEDDING = {"embedding_model": "fake-model", "embedding_dimensions": 3}


def fresh_tables(connection: psycopg.Connection[TupleRow]) -> None:
    connection.execute("DROP TABLE IF EXISTS chunks, embedding_cache")
    connection.commit()


@pytest.mark.integration
def test_ingest_writes_all_records_and_can_run_twice(
    tmp_path: Path, db_connection: psycopg.Connection[TupleRow]
) -> None:
    fresh_tables(db_connection)
    write_corpus(tmp_path, PAGES)
    embedder = FakeEmbedder()

    first = ingest(
        db_connection,
        tmp_path,
        expected_version=VERSION,
        embedder=embedder,
        reset=True,
        **EMBEDDING,
        **CHUNKING,
    )
    second = ingest(
        db_connection,
        tmp_path,
        expected_version=VERSION,
        embedder=embedder,
        **EMBEDDING,
        **CHUNKING,
    )

    row = db_connection.execute("SELECT count(*) FROM chunks").fetchone()
    assert row is not None and row[0] == second.chunks == 3
    assert (first.embedded_now, first.from_cache) == (3, 0)
    assert (second.embedded_now, second.from_cache) == (0, 3)  # the cache saves every API call
    assert len(embedder.calls) == 1


@pytest.mark.integration
def test_identical_texts_are_embedded_once(db_connection: psycopg.Connection[TupleRow]) -> None:
    fresh_tables(db_connection)
    apply_schema(db_connection, dimensions=3)
    embedder = FakeEmbedder()

    vectors, embedded_now, from_cache = embed_with_cache(
        db_connection, ["same", "other", "same"], embedder, model="fake-model", dimensions=3
    )

    assert embedder.calls == [["same", "other"]]
    assert vectors[0] == vectors[2]
    assert (embedded_now, from_cache) == (2, 0)
