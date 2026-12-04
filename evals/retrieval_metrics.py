"""Retrieval metrics: recall@5, @20, @50 and MRR@10, per question first and averaged after.

For each answerable golden case, retrieval returns RETRIEVE_K chunks. The rank of the case is
the position (from 1) of the first chunk that matches any of its expected sources, or None.

- recall@5 of one question: 1 when the rank is 5 or better, else 0. The five chunks are what
  the LLM gets. Because several expected sources are alternatives (any of them answers the
  question), this is a hit rate: did the answer reach the model at all.
- recall@20 and recall@50: the same for the first 20 and 50 chunks. A reranker reorders a pool
  of candidates, so these show what it could still bring into the top 5. A source missing
  from the top 50 is out of any reranker's reach.
- reciprocal rank: 1 / rank when the rank is 10 or better, else 0. MRR is its mean. The cutoff
  at 10 keeps MRR comparable with the reports made when retrieval took only 10 chunks, and
  lets it tell "just missed, at 6" apart from "nowhere near".

Results are kept per question, so a later variant can be compared question by question.
"""

from collections.abc import Sequence

from pydantic import BaseModel, computed_field

from docs_copilot.retrieval.vector import RetrievedChunk
from evals.golden_set import Author, Category, GoldenCase, Style

RECALL_K = 5  # the chunks the LLM gets
MRR_K = 10
RETRIEVE_K = 50


def first_relevant_rank(case: GoldenCase, chunks: Sequence[RetrievedChunk]) -> int | None:
    """Position (from 1) of the first chunk matching any expected source, None if none does."""
    for position, chunk in enumerate(chunks, start=1):
        if any(source.matches(chunk) for source in case.expected_sources):
            return position
    return None


class QuestionResult(BaseModel):
    id: str
    category: Category
    question: str
    rank: int | None
    retrieved: list[str]  # "page > heading > ..." of every retrieved chunk, best first
    # Copied from the golden case (v2 labels), None for v1 cases.
    style: Style | None = None
    messy: bool | None = None
    author: Author | None = None

    @computed_field  # type: ignore[prop-decorator]  # mypy does not know pydantic's decorator
    @property
    def recall_at_5(self) -> float:
        return self.recall_at(RECALL_K)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def recall_at_20(self) -> float:
        return self.recall_at(20)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def recall_at_50(self) -> float:
        return self.recall_at(50)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reciprocal_rank(self) -> float:
        if self.rank is None or self.rank > MRR_K:
            return 0.0
        return 1.0 / self.rank

    def recall_at(self, k: int) -> float:
        """1.0 when the first expected source is within the first k chunks, else 0.0."""
        return 1.0 if self.rank is not None and self.rank <= k else 0.0


class Scores(BaseModel):
    questions: int
    recall_at_5: float
    recall_at_20: float
    recall_at_50: float
    mrr: float


def scores_of(results: Sequence[QuestionResult]) -> Scores:
    if not results:
        raise ValueError("no questions to score")
    count = len(results)
    return Scores(
        questions=count,
        recall_at_5=sum(result.recall_at_5 for result in results) / count,
        recall_at_20=sum(result.recall_at_20 for result in results) / count,
        recall_at_50=sum(result.recall_at_50 for result in results) / count,
        mrr=sum(result.reciprocal_rank for result in results) / count,
    )


class ReportMetadata(BaseModel):
    """What the numbers depend on, so two reports are only compared when that makes sense."""

    variant: str
    corpus_version: str
    embedding_model: str
    reranker_model: str | None = None  # None for variants without a reranker
    golden_sha256: str
    git_commit: str
    created_at: str
    retrieve_k: int
    run_id: str | None = None  # links the report to runs/*_<run_id>.jsonl; None in older ones


class RetrievalReport(BaseModel):
    metadata: ReportMetadata
    overall: Scores
    by_category: dict[str, Scores]
    # Empty when the golden set has no v2 labels. pydantic copies the {} default per report.
    by_style: dict[str, Scores] = {}
    by_messy: dict[str, Scores] = {}  # keys "messy" and "clean"
    by_author: dict[str, Scores] = {}
    questions: list[QuestionResult]
