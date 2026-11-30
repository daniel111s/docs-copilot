"""Check the golden file: uv run python -m evals.check_golden [evals/golden/golden.jsonl]

Validates the format of every case and that every expected source (page and heading) exists in
the downloaded corpus. With --db it also checks that every expected source matches at least one
chunk in the local database. Prints all problems at once, or a summary when there are none.
No API calls.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.config import get_settings
from docs_copilot.db import connect
from docs_copilot.ingest.pipeline import ManifestError
from docs_copilot.retrieval.vector import RetrievedChunk
from evals.golden_set import (
    GoldenCase,
    GoldenSetError,
    check_against_chunks,
    check_sources,
    load_golden,
)

DEFAULT_GOLDEN = Path("evals/golden/golden.jsonl")

CHUNKS_SQL = """
    SELECT id, source_path, source_url, heading_path, content
    FROM chunks
    WHERE corpus_version = %(corpus_version)s
    ORDER BY id
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Returns the exit code: 0 when the file is fine, 1 when it has problems."""
    args = parse_args(argv)
    if not args.golden.exists():
        print(f"No golden file at {args.golden}")
        return 1
    try:
        cases = load_golden(args.golden)
    except GoldenSetError as error:
        print_problems(error.problems)
        return 1

    try:
        problems = check_sources(cases, args.corpus, args.version)
    except ManifestError as error:  # corpus not downloaded, other version or changed files
        print(error)
        return 1
    if not problems and args.db:
        with connect(get_settings().database_url) as connection:
            problems = check_against_chunks(cases, load_chunks(connection, args.version))
    if problems:
        print_problems(problems)
        return 1
    print(summary(cases))
    return 0


def load_chunks(connection: psycopg.Connection[TupleRow], version: str) -> list[RetrievedChunk]:
    """All ingested chunks of one corpus version. Score is 0: they are not search results."""
    rows = connection.execute(CHUNKS_SQL, {"corpus_version": version}).fetchall()
    return [
        RetrievedChunk(
            chunk_id=int(chunk_id),
            source_path=str(page),
            source_url=str(url),
            heading_path=tuple(heading_path),
            content=str(content),
            score=0.0,
        )
        for chunk_id, page, url, heading_path, content in rows
    ]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the golden set file.")
    parser.add_argument("golden", nargs="?", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--corpus", type=Path, help="downloaded docs (default: from settings)")
    parser.add_argument("--version", help="Spring Boot version (default: from settings)")
    parser.add_argument(
        "--db", action="store_true", help="also check the sources against the ingested chunks"
    )
    args = parser.parse_args(argv)
    # Settings are read only when needed, so tests can pass everything on the command line.
    if args.corpus is None or args.version is None:
        settings = get_settings()
        args.corpus = args.corpus or settings.corpus_dir
        args.version = args.version or settings.spring_boot_version
    return args


def print_problems(problems: list[str]) -> None:
    print(f"{len(problems)} problem(s):")
    for problem in problems:
        print(f"  {problem}")


def summary(cases: list[GoldenCase]) -> str:
    answerable = sum(case.answerable for case in cases)
    lines = [
        f"OK: {len(cases)} cases, {answerable} answerable, "
        f"{len(cases) - answerable} not in the docs",
        "By category:",
    ]
    for category, count in sorted(Counter(case.category for case in cases).items()):
        lines.append(f"  {category.value}: {count}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
