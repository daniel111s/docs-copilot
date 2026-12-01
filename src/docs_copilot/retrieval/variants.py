"""One entry point for every retrieval variant, so callers choose a variant by name.

The command line, the API and the evals all call `retrieve_with_variant`. The variant comes
from the RETRIEVAL_VARIANT setting, or from --variant in the evals.
"""

from typing import assert_never

import psycopg
from psycopg.rows import TupleRow

from docs_copilot.config import RetrievalVariant
from docs_copilot.embeddings import QueryEmbedder
from docs_copilot.retrieval.hybrid import retrieve_hybrid
from docs_copilot.retrieval.vector import RetrievedChunk, retrieve_by_vector


async def retrieve_with_variant(
    variant: RetrievalVariant,
    connection: psycopg.AsyncConnection[TupleRow],
    embedder: QueryEmbedder,
    question: str,
    *,
    corpus_version: str,
    k: int,
) -> list[RetrievedChunk]:
    """The k chunks the given variant finds for the question, best first."""
    match variant:
        case "vector":
            return await retrieve_by_vector(
                connection, embedder, question, corpus_version=corpus_version, k=k
            )
        case "hybrid":
            return await retrieve_hybrid(
                connection, embedder, question, corpus_version=corpus_version, k=k
            )
        case _:
            assert_never(variant)
