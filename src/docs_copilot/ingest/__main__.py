"""Command line entry point: uv run python -m docs_copilot.ingest --source data/raw [--reset]

`python -m docs_copilot.ingest` runs this file. It only reads the arguments and settings and
prints the result; the work happens in pipeline.py.
"""

import argparse
import logging
from pathlib import Path

from docs_copilot.config import get_settings
from docs_copilot.db import connect
from docs_copilot.ingest.pipeline import ingest
from docs_copilot.ingest.tokens import load_token_counter

logger = logging.getLogger("docs_copilot.ingest")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Chunk the downloaded docs into Postgres.")
    parser.add_argument("--source", type=Path, default=settings.corpus_dir)
    parser.add_argument("--reset", action="store_true", help="drop and recreate the table first")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    count_tokens = load_token_counter(settings.tokenizer_path, settings.tokenizer_sha256)
    with connect(settings.database_url) as connection:
        stats = ingest(
            connection,
            args.source,
            expected_version=settings.spring_boot_version,
            min_tokens=settings.chunk_min_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_ratio=settings.chunk_overlap_ratio,
            count_tokens=count_tokens,
            reset=args.reset,
        )
    logger.info(
        "Ingested %d pages into %d chunks (%s). Tokens min/median/max: %d/%.0f/%d. "
        "Below %d: %d, above %d: %d.",
        stats.pages,
        stats.chunks,
        settings.spring_boot_version,
        stats.min_tokens,
        stats.median_tokens,
        stats.max_tokens,
        settings.chunk_min_tokens,
        stats.below_min,
        settings.chunk_max_tokens,
        stats.above_max,
    )


if __name__ == "__main__":
    main()
