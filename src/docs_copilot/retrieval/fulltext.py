"""Full-text retrieval: the k chunks whose words best match the question's words.

Postgres turns text into lexemes with the `english` configuration: lowercase, stop words
("the", "is") dropped, words stemmed ("configuring" -> "configur"). Dotted names such as
`spring.data.redis.host` stay one lexeme, so a property name matches only itself. That exact
matching is what full-text adds to vector search, which can blur close names together.

`plainto_tsquery` joins the question's lexemes with AND (`&`). A chunk rarely contains every
word of a long natural question, so AND finds almost nothing. The query below swaps `&` for OR
(`|`): a chunk matches when it shares any lexeme, and `ts_rank` orders the matches by how
often they contain the question's lexemes. The swap happens on lexemes that Postgres already
quoted, and the result is cast with `::tsquery`, which does not stem them a second time.
"""

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.retrieval.vector import RetrievedChunk

MATCHING_CHUNKS_SQL = """
    WITH search AS (
        SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery
               AS query
    )
    SELECT id, source_path, source_url, heading_path, content,
           ts_rank(content_tsv, query) AS score
    FROM chunks, search
    WHERE corpus_version = %(corpus_version)s
      AND content_tsv @@ query
    ORDER BY score DESC, id
    LIMIT %(k)s
"""


async def retrieve_by_text(
    connection: psycopg.AsyncConnection[TupleRow],
    question: str,
    *,
    corpus_version: str,
    k: int = 5,
) -> list[RetrievedChunk]:
    """The k chunks of one corpus version that best match the question's words, best first.

    Fewer than k when fewer chunks share a word with the question; none when the question has
    only stop words. The score is ts_rank: higher is better, with no fixed upper bound.
    """
    if not question.strip():
        raise ValueError("question must not be empty")
    if k <= 0:
        raise ValueError("k must be positive")

    cursor = await connection.execute(
        MATCHING_CHUNKS_SQL, {"question": question, "corpus_version": corpus_version, "k": k}
    )
    rows = await cursor.fetchall()
    return [
        RetrievedChunk(
            chunk_id=int(chunk_id),
            source_path=str(source_path),
            source_url=str(source_url),
            heading_path=tuple(heading_path),
            content=str(content),
            score=float(score),
        )
        for chunk_id, source_path, source_url, heading_path, content, score in rows
    ]
