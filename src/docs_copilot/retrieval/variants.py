"""One entry point for every retrieval variant, so callers choose a variant by name.

The command line, the API and the evals all call `retrieve_with_variant`. The variant comes
from the RETRIEVAL_VARIANT setting, or from --variant in the evals.

- vector: pgvector only.
- hybrid: vector + full-text, fused with RRF.
- vector_rerank: the reranker reorders the vector top RERANK_CANDIDATES.
- hybrid_rerank: the reranker reorders the hybrid top RERANK_CANDIDATES.
"""

from typing import assert_never

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.config import RetrievalVariant
from docs_copilot.embeddings import QueryEmbedder
from docs_copilot.retrieval.hybrid import retrieve_hybrid
from docs_copilot.retrieval.rerank import RERANK_CANDIDATES, Reranker
from docs_copilot.retrieval.vector import RetrievedChunk, retrieve_by_vector


async def retrieve_with_variant(
    variant: RetrievalVariant,
    connection: psycopg.AsyncConnection[TupleRow],
    embedder: QueryEmbedder,
    reranker: Reranker,
    question: str,
    *,
    corpus_version: str,
    k: int,
) -> list[RetrievedChunk]:
    """The k chunks the given variant finds for the question, best first."""
    if k <= 0:
        raise ValueError("k must be positive")
    candidates = max(k, RERANK_CANDIDATES)
    match variant:
        case "vector":
            return await retrieve_by_vector(
                connection, embedder, question, corpus_version=corpus_version, k=k
            )
        case "hybrid":
            return await retrieve_hybrid(
                connection, embedder, question, corpus_version=corpus_version, k=k
            )
        case "vector_rerank":
            pool = await retrieve_by_vector(
                connection, embedder, question, corpus_version=corpus_version, k=candidates
            )
            return await reranker.rerank(question, pool, k=k)
        case "hybrid_rerank":
            pool = await retrieve_hybrid(
                connection, embedder, question, corpus_version=corpus_version, k=candidates
            )
            return await reranker.rerank(question, pool, k=k)
        case _:
            assert_never(variant)


def uses_reranker(variant: RetrievalVariant) -> bool:
    """Whether the variant calls the reranker (and so whether its model matters for a report)."""
    match variant:
        case "vector" | "hybrid":
            return False
        case "vector_rerank" | "hybrid_rerank":
            return True
        case _:
            assert_never(variant)
