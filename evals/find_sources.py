"""Find candidate sources for a golden case: uv run python -m evals.find_sources "server.port"

Full-text search (Postgres tsvector) over the ingested chunks. It shows the page and headings
to copy into expected_sources, with a short snippet. Uses only the local database: no embedding
or LLM calls, so it costs nothing and its ranking is independent of the vector retrieval that
the golden set is meant to evaluate.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.config import get_settings
from docs_copilot.db import connect

DEFAULT_LIMIT = 10

# websearch_to_tsquery understands what people type: words, "quoted phrases", OR and -minus.
# ts_headline marks the matched words with ** in a short fragment of the chunk.
SEARCH_SQL = """
    SELECT source_path, heading_path, content,
           ts_headline('english', content, query,
                       'StartSel=**, StopSel=**, MaxFragments=1, MaxWords=30, MinWords=10'),
           ts_rank(content_tsv, query) AS rank
    FROM chunks, websearch_to_tsquery('english', %(query)s) AS query
    WHERE corpus_version = %(corpus_version)s AND content_tsv @@ query
    ORDER BY rank DESC, id
    LIMIT %(limit)s
"""


@dataclass(frozen=True)
class SourceHit:
    page: str
    heading_path: tuple[str, ...]  # headings shared by the whole chunk
    headings_inside: tuple[str, ...]  # section headings that start inside the chunk text
    snippet: str
    rank: float


def find_sources(
    connection: psycopg.Connection[TupleRow], query: str, *, corpus_version: str, limit: int
) -> list[SourceHit]:
    rows = connection.execute(
        SEARCH_SQL, {"query": query, "corpus_version": corpus_version, "limit": limit}
    ).fetchall()
    return [
        SourceHit(
            page=str(page),
            heading_path=tuple(heading_path),
            headings_inside=headings_in(str(content)),
            snippet=" ".join(str(snippet).split()),  # one line, without the original breaks
            rank=float(rank),
        )
        for page, heading_path, content, snippet, rank in rows
    ]


def headings_in(content: str) -> tuple[str, ...]:
    """The Markdown heading lines ("## Heading") the chunker put in front of each section."""
    return tuple(
        line.lstrip("#").strip()
        for line in content.splitlines()
        if line.startswith("#") and line.lstrip("#").startswith(" ")
    )


def format_hits(hits: list[SourceHit]) -> str:
    if not hits:
        return "No chunk contains these words."
    lines = []
    for number, hit in enumerate(hits, start=1):
        lines.append(f"{number}. {hit.page}  (rank {hit.rank:.3f})")
        lines.append(f"   path:     {' > '.join(hit.heading_path)}")
        if hit.headings_inside:
            lines.append(f"   sections: {' | '.join(hit.headings_inside)}")
        lines.append(f"   {hit.snippet}")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Find candidate sources for a golden case.")
    parser.add_argument(
        "query", help='words to look for, e.g. "server.port" or "graceful shutdown"'
    )
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args(argv)
    settings = get_settings()
    with connect(settings.database_url) as connection:
        hits = find_sources(
            connection, args.query, corpus_version=settings.spring_boot_version, limit=args.limit
        )
    print(format_hits(hits))


if __name__ == "__main__":
    main()
