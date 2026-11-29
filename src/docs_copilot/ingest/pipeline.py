"""Ingestion pipeline: downloaded HTML files -> parsed blocks -> chunks -> rows in Postgres.

Every step before the database write is a plain function without side effects, so it can be
tested without a database. Only `ingest` touches Postgres.
"""

import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.db import ChunkRecord, apply_schema, replace_chunks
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


def ingest(
    connection: psycopg.Connection[TupleRow],
    source_dir: Path,
    *,
    expected_version: str,
    min_tokens: int,
    max_tokens: int,
    overlap_ratio: float,
    count_tokens: TokenCounter,
    reset: bool = False,
) -> IngestStats:
    """Run the whole pipeline and replace the chunks of this corpus version in the database.

    All files are read and chunked before the database is touched, so a broken file never
    leaves a half-written index behind.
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
    apply_schema(connection, reset=reset)
    replace_chunks(connection, manifest.spring_boot_version, records)
    return summarize(
        records, pages=len(manifest.pages), min_tokens=min_tokens, max_tokens=max_tokens
    )
