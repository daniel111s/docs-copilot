"""Command line entry point: uv run python -m docs_copilot.ingest --source data/raw [--reset]

`python -m docs_copilot.ingest` runs this file. It only reads the arguments and settings, builds
the HTTP client and the embedder, and prints the result; the work happens in pipeline.py.

New texts are sent to the Voyage embedding API (VOYAGE_API_KEY), texts seen before come from
the embedding cache in Postgres.
"""

import argparse
import logging
from pathlib import Path

import httpx

from docs_copilot.config import Settings, get_settings
from docs_copilot.db import connect
from docs_copilot.embeddings import create_embedder
from docs_copilot.ingest.pipeline import ingest
from docs_copilot.ingest.tokens import load_token_counter
from docs_copilot.logging_setup import log_event
from docs_copilot.run_context import logged_run

logger = logging.getLogger("docs_copilot.ingest")

EMBEDDING_TIMEOUT_SECONDS = 60.0


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Chunk and embed the docs into Postgres.")
    parser.add_argument("--source", type=Path, default=settings.corpus_dir)
    parser.add_argument("--reset", action="store_true", help="drop and recreate the chunks table")
    args = parser.parse_args()

    with logged_run("ingest", settings, source=args.source, reset=args.reset):
        run_ingest(settings, args.source, reset=args.reset)


def run_ingest(settings: Settings, source: Path, *, reset: bool) -> None:
    count_tokens = load_token_counter(settings.tokenizer_path, settings.tokenizer_sha256)
    with (
        httpx.Client(timeout=EMBEDDING_TIMEOUT_SECONDS) as client,
        connect(settings.database_url) as connection,
    ):
        embedder = create_embedder(settings, client, count_tokens)
        stats = ingest(
            connection,
            source,
            expected_version=settings.spring_boot_version,
            min_tokens=settings.chunk_min_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_ratio=settings.chunk_overlap_ratio,
            count_tokens=count_tokens,
            embedder=embedder,
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
            reset=reset,
        )
    cost = embedder.total_tokens * settings.embedding_price_per_million_tokens / 1_000_000
    log_event(
        logger,
        "ingest.done",
        corpus_version=settings.spring_boot_version,
        pages=stats.pages,
        chunks=stats.chunks,
        min_tokens=stats.min_tokens,
        median_tokens=stats.median_tokens,
        max_tokens=stats.max_tokens,
        below_min=stats.below_min,
        above_max=stats.above_max,
        embedded_now=stats.embedded_now,
        from_cache=stats.from_cache,
        embedding_tokens=embedder.total_tokens,
        cost_usd=cost,
    )


if __name__ == "__main__":
    main()
