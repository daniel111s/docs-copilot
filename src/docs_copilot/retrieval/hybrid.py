"""Hybrid retrieval: vector search and full-text search, merged with Reciprocal Rank Fusion.

The two searches miss different questions. Vector search finds chunks that mean the same as the
question in other words; full-text search finds chunks that contain its exact words, such as a
property name. Each search returns CANDIDATES chunks, RRF merges the two lists, and the best k
of the merged list are returned.

CANDIDATES is much larger than k so that a chunk ranked, say, 20th by one search and 3rd by the
other can still reach the top k after fusion. With 50 it costs little: two indexed queries over
a few hundred chunks.
"""

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.embeddings import QueryEmbedder
from docs_copilot.retrieval.fulltext import retrieve_by_text
from docs_copilot.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from docs_copilot.retrieval.vector import RetrievedChunk, retrieve_by_vector

CANDIDATES = 50


async def retrieve_hybrid(
    connection: psycopg.AsyncConnection[TupleRow],
    embedder: QueryEmbedder,
    question: str,
    *,
    corpus_version: str,
    k: int = 5,
) -> list[RetrievedChunk]:
    """The best k chunks after fusing vector and full-text results. Scores are RRF scores.

    The two searches run one after the other: one psycopg connection runs one query at a time.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    candidates = max(k, CANDIDATES)
    by_vector = await retrieve_by_vector(
        connection, embedder, question, corpus_version=corpus_version, k=candidates
    )
    by_text = await retrieve_by_text(
        connection, question, corpus_version=corpus_version, k=candidates
    )
    fused = reciprocal_rank_fusion([by_vector, by_text], k=DEFAULT_RRF_K)
    return fused[:k]
