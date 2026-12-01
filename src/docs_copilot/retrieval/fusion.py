"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one.

Each list gives a chunk the score 1 / (k + rank), with rank counted from 1, and a chunk's fused
score is the sum over the lists it appears in. Only positions count, not the lists' own scores,
so a cosine similarity and a full-text rank can be merged although their scales differ.

k damps the top positions: with k=60, first place (1/61) is worth little more than tenth place
(1/70), so a chunk that both lists rank fairly well beats one that only a single list ranks
first. 60 is the value from the paper that introduced RRF (Cormack, Clarke and Buettcher, 2009).
"""

from collections.abc import Sequence
from dataclasses import replace

from docs_copilot.retrieval.vector import RetrievedChunk

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]], *, k: int = DEFAULT_RRF_K
) -> list[RetrievedChunk]:
    """All chunks from all lists, best fused score first, ties broken by the smaller chunk id.

    The returned chunks carry the fused score in place of the score their list gave them.
    """
    if k < 0:
        raise ValueError("k must not be negative")

    fused_scores: dict[int, float] = {}
    chunks_by_id: dict[int, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1 / (k + rank)
            chunks_by_id.setdefault(chunk.chunk_id, chunk)

    def best_first(chunk_id: int) -> tuple[float, int]:
        # Sorting goes from small to large, so the score is negated: the highest score first.
        return (-fused_scores[chunk_id], chunk_id)

    fused = []
    for chunk_id in sorted(fused_scores, key=best_first):
        fused.append(replace(chunks_by_id[chunk_id], score=fused_scores[chunk_id]))
    return fused
