"""Reciprocal Rank Fusion on plain lists of chunks: no database, no API."""

import pytest

from docs_copilot.retrieval.fusion import reciprocal_rank_fusion
from docs_copilot.retrieval.vector import RetrievedChunk


def chunk(chunk_id: int, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, "web/a.html", "https://x/web/a.html", ("A",), "Text.", score)


def ids(chunks: list[RetrievedChunk]) -> list[int]:
    return [c.chunk_id for c in chunks]


def test_a_chunk_ranked_well_in_both_lists_comes_first() -> None:
    by_vector = [chunk(1), chunk(2), chunk(3)]
    by_text = [chunk(2), chunk(3), chunk(4)]

    fused = reciprocal_rank_fusion([by_vector, by_text], k=60)

    # 2: 1/62 + 1/61, 3: 1/63 + 1/62, 1: 1/61, 4: 1/63
    assert ids(fused) == [2, 3, 1, 4]


def test_score_is_the_sum_of_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion([[chunk(1), chunk(2)], [chunk(2)]], k=60)

    scores = {c.chunk_id: c.score for c in fused}
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)


def test_original_scores_are_ignored() -> None:
    # Cosine similarity and ts_rank have different scales; only positions count.
    by_vector = [chunk(1, score=0.9), chunk(2, score=0.1)]
    by_text = [chunk(3, score=50.0)]

    fused = reciprocal_rank_fusion([by_vector, by_text], k=60)

    assert ids(fused) == [1, 3, 2]


def test_ties_are_broken_by_chunk_id() -> None:
    # 5 and 7 are both first in one list, so their scores are equal.
    fused = reciprocal_rank_fusion([[chunk(7)], [chunk(5)]], k=60)

    assert ids(fused) == [5, 7]


def test_a_smaller_k_rewards_the_top_positions_more() -> None:
    # 1 is first in one list only; 2 is fourth in both.
    lists = [
        [chunk(1), chunk(10), chunk(11), chunk(2)],
        [chunk(3), chunk(12), chunk(13), chunk(2)],
    ]

    # k=60: 2 gets 2/64, more than 1/61 for 1. Agreement between the lists wins.
    assert ids(reciprocal_rank_fusion(lists, k=60))[0] == 2
    # k=1: 2 gets 2/5, less than 1/2 for 1. A single first place wins.
    assert ids(reciprocal_rank_fusion(lists, k=1))[0] == 1


def test_a_chunk_found_by_one_list_only_is_kept() -> None:
    fused = reciprocal_rank_fusion([[chunk(1)], []], k=60)

    assert ids(fused) == [1]


def test_no_lists_give_no_chunks() -> None:
    assert reciprocal_rank_fusion([], k=60) == []


def test_negative_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([[chunk(1)]], k=-1)
