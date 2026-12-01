"""Retrieval metrics per question and their averages. Cases and chunks are made-up fixtures."""

import pytest

from docs_copilot.retrieval.vector import RetrievedChunk
from evals.golden_set import Category, GoldenCase
from evals.retrieval_metrics import QuestionResult, first_relevant_rank, scores_of

URL = "https://docs.spring.io/spring-boot/3.5/reference/"


def case(*sources: tuple[str, str], category: str = "property") -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": "t001",
            "question": "Fixture question?",
            "expected_answer": "Fixture answer.",
            "expected_sources": [{"page": page, "heading": heading} for page, heading in sources],
            "category": category,
            "answerable": True,
        }
    )


def chunk(page: str, *headings: str) -> RetrievedChunk:
    return RetrievedChunk(1, page, URL + page, ("Page", *headings), "Text.", 0.5)


def other(number: int) -> RetrievedChunk:
    return chunk(f"other/{number}.html", "Elsewhere")


def test_rank_is_the_position_of_the_first_matching_chunk_counted_from_one() -> None:
    chunks = [other(1), other(2), chunk("web/a.html", "B"), chunk("web/a.html", "B")]

    assert first_relevant_rank(case(("web/a.html", "B")), chunks) == 3


def test_rank_is_none_when_no_retrieved_chunk_matches() -> None:
    assert first_relevant_rank(case(("web/a.html", "B")), [other(1), other(2)]) is None


def test_any_of_several_expected_sources_counts() -> None:
    golden = case(("web/a.html", "B"), ("web/c.html", "D"))

    assert first_relevant_rank(golden, [other(1), chunk("web/c.html", "D")]) == 2


@pytest.mark.parametrize(
    ("rank", "recall_at_5", "recall_at_20", "recall_at_50", "reciprocal_rank"),
    [
        (1, 1.0, 1.0, 1.0, 1.0),
        (5, 1.0, 1.0, 1.0, 0.2),
        (6, 0.0, 1.0, 1.0, 1 / 6),
        (10, 0.0, 1.0, 1.0, 0.1),
        (11, 0.0, 1.0, 1.0, 0.0),  # MRR counts only the top 10
        (20, 0.0, 1.0, 1.0, 0.0),
        (21, 0.0, 0.0, 1.0, 0.0),
        (50, 0.0, 0.0, 1.0, 0.0),
        (None, 0.0, 0.0, 0.0, 0.0),
    ],
)
def test_recall_at_each_cutoff_and_reciprocal_rank_in_the_top_10(
    rank: int | None,
    recall_at_5: float,
    recall_at_20: float,
    recall_at_50: float,
    reciprocal_rank: float,
) -> None:
    # recall@5 is what the LLM gets; recall@20 and @50 show what a reranker could still reach.
    result = QuestionResult(
        id="t001", category=Category.PROPERTY, question="Q?", rank=rank, retrieved=[]
    )

    assert result.recall_at_5 == recall_at_5
    assert result.recall_at_20 == recall_at_20
    assert result.recall_at_50 == recall_at_50
    assert result.reciprocal_rank == pytest.approx(reciprocal_rank)


def test_scores_average_over_questions() -> None:
    results = [
        QuestionResult(id=f"t{n}", category=Category.PROPERTY, question="Q?", rank=r, retrieved=[])
        for n, r in enumerate([1, 2, None, 7, 30])
    ]

    scores = scores_of(results)

    assert scores.questions == 5
    assert scores.recall_at_5 == pytest.approx(2 / 5)
    assert scores.recall_at_20 == pytest.approx(3 / 5)
    assert scores.recall_at_50 == pytest.approx(4 / 5)
    assert scores.mrr == pytest.approx((1 + 0.5 + 0 + 1 / 7 + 0) / 5)


def test_scores_of_no_questions_are_rejected() -> None:
    with pytest.raises(ValueError, match="no questions"):
        scores_of([])
