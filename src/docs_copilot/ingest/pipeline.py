"""Ingestion pipeline: HTML files -> parsed blocks -> chunks -> embeddings -> rows in Postgres.

Parsing and chunking are plain functions without side effects, so they are tested without a
database. Embeddings come from the cache when the same text was embedded before, and only new
texts go to the embedding API.
"""

import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.db import (
    ChunkRecord,
    apply_schema,
    content_hash,
    load_cached_embeddings,
    replace_chunks,
    save_cached_embeddings,
)
from docs_copilot.embeddings import Embedder, InputType
from docs_copilot.ingest.chunker import TokenCounter, chunk_page
from docs_copilot.ingest.download import (
    MANIFEST_FILE,
    Manifest,
    ManifestPage,
    safe_path,
    sha256_of,
)
from docs_copilot.ingest.html_parser import parse_page

DOWNLOAD_COMMAND = "uv run python -m docs_copilot.ingest.download"


class ManifestError(Exception):
    """The downloaded corpus is missing, of the wrong version or was changed after download."""


@dataclass(frozen=True)
class IngestStats:
    pages: int
    chunks: int
    min_tokens: int
    median_tokens: float
    max_tokens: int
    below_min: int  # chunks smaller than the configured minimum
    above_max: int  # chunks larger than the configured maximum (oversized code or tables)
    embedded_now: int = 0  # distinct texts sent to the embedding API in this run
    from_cache: int = 0  # distinct texts whose vectors came from the cache


def load_manifest(source_dir: Path, expected_version: str) -> Manifest:
    """Read manifest.json and check that it describes the pinned Spring Boot version."""
    path = source_dir / MANIFEST_FILE
    if not path.exists():
        raise ManifestError(
            f"No {MANIFEST_FILE} in {source_dir}. Run the download first: {DOWNLOAD_COMMAND}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    manifest = Manifest(
        spring_boot_version=data["spring_boot_version"],
        downloaded_at=data["downloaded_at"],
        pages=[ManifestPage(**page) for page in data["pages"]],
    )
    if manifest.spring_boot_version != expected_version:
        raise ManifestError(
            f"Corpus in {source_dir} is {manifest.spring_boot_version}, "
            f"expected {expected_version}. Run the download again: {DOWNLOAD_COMMAND}"
        )
    return manifest


def read_verified_page(source_dir: Path, page: ManifestPage) -> str:
    """Read one page and check that its content still matches the checksum in the manifest.

    The path comes from manifest.json, so it must stay inside source_dir (see safe_path).
    """
    html = safe_path(source_dir, page.path).read_text(encoding="utf-8")
    if sha256_of(html) != page.sha256:
        raise ManifestError(f"{page.path} changed after download (checksum mismatch)")
    return html


def build_records(
    source_dir: Path,
    manifest: Manifest,
    *,
    min_tokens: int,
    max_tokens: int,
    overlap_ratio: float,
    count_tokens: TokenCounter,
) -> list[ChunkRecord]:
    """Parse and chunk every page. Pages go in path order, so the result is always the same."""
    records: list[ChunkRecord] = []
    for page in sorted(manifest.pages, key=lambda p: p.path):
        parsed = parse_page(read_verified_page(source_dir, page))
        chunks = chunk_page(
            parsed,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            overlap_ratio=overlap_ratio,
            count_tokens=count_tokens,
        )
        records.extend(
            ChunkRecord(
                source_path=page.path,
                source_url=page.url,
                heading_path=chunk.heading_path,
                position=chunk.position,
                content=chunk.text,
                token_count=chunk.token_count,
            )
            for chunk in chunks
        )
    return records


def summarize(
    records: Sequence[ChunkRecord], *, pages: int, min_tokens: int, max_tokens: int
) -> IngestStats:
    """Numbers worth checking after every ingestion run."""
    sizes = [record.token_count for record in records]
    if not sizes:
        return IngestStats(pages, 0, 0, 0.0, 0, 0, 0)
    return IngestStats(
        pages=pages,
        chunks=len(sizes),
        min_tokens=min(sizes),
        median_tokens=statistics.median(sizes),
        max_tokens=max(sizes),
        below_min=sum(size < min_tokens for size in sizes),
        above_max=sum(size > max_tokens for size in sizes),
    )


def embed_with_cache(
    connection: psycopg.Connection[TupleRow],
    texts: Sequence[str],
    embedder: Embedder,
    *,
    model: str,
    dimensions: int,
) -> tuple[list[list[float]], int, int]:
    """Vectors for `texts` in the same order, plus how many distinct texts were embedded now
    and how many came from the cache.

    Texts are keyed by their SHA-256, so an unchanged chunk is never paid for twice, even after
    --reset or a change in chunking that leaves its text the same. New vectors are saved to the
    cache before the chunks are written, so a later failure does not lose them.
    """
    hashes = [content_hash(text) for text in texts]
    text_by_hash = dict(zip(hashes, texts, strict=True))  # duplicates collapse into one entry
    cached = load_cached_embeddings(
        connection, list(text_by_hash), model=model, dimensions=dimensions
    )
    missing = [text_hash for text_hash in text_by_hash if text_hash not in cached]
    new_vectors: dict[str, list[float]] = {}
    if missing:
        vectors = embedder.embed([text_by_hash[h] for h in missing], InputType.DOCUMENT)
        new_vectors = dict(zip(missing, vectors, strict=True))
        save_cached_embeddings(connection, new_vectors, model=model, dimensions=dimensions)
    all_vectors = cached | new_vectors
    return [all_vectors[text_hash] for text_hash in hashes], len(missing), len(cached)


def ingest(
    connection: psycopg.Connection[TupleRow],
    source_dir: Path,
    *,
    expected_version: str,
    min_tokens: int,
    max_tokens: int,
    overlap_ratio: float,
    count_tokens: TokenCounter,
    embedder: Embedder,
    embedding_model: str,
    embedding_dimensions: int,
    reset: bool = False,
) -> IngestStats:
    """Run the whole pipeline and replace the chunks of this corpus version in the database.

    All files are read, chunked and embedded before the chunks table changes, so a broken file
    or a failed API call never leaves a half-written index behind.
    """
    manifest = load_manifest(source_dir, expected_version)
    records = build_records(
        source_dir,
        manifest,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        overlap_ratio=overlap_ratio,
        count_tokens=count_tokens,
    )
    apply_schema(connection, dimensions=embedding_dimensions, reset=reset)
    vectors, embedded_now, from_cache = embed_with_cache(
        connection,
        [record.content for record in records],
        embedder,
        model=embedding_model,
        dimensions=embedding_dimensions,
    )
    replace_chunks(connection, manifest.spring_boot_version, records, vectors)
    stats = summarize(
        records, pages=len(manifest.pages), min_tokens=min_tokens, max_tokens=max_tokens
    )
    return replace(stats, embedded_now=embedded_now, from_cache=from_cache)
