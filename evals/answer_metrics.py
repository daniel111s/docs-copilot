"""Answer metrics: faithfulness, correctness and refusal, per question first and averaged after.

- faithfulness: for every answer that is not "not found". The judge checks that each claim is in
  the sources the service was given (evals/judge.py).
- correctness: for answerable questions. The judge checks the answer against the reference
  answer of the golden case. Saying "not found" to an answerable question is a fail, with no
  judge call.
- answered correctness: correctness of the answered questions only, next to the count of
  answerable questions answered "not found", so the two causes of a low correctness show apart.
- refusal: for questions the docs do not answer. 1 when the service said it could not find the
  answer, checked in code, not by the judge.

An answer that cites a source it was not given fails faithfulness and correctness: the service
would show an error instead of the answer.

A score of None means the metric does not apply to the question, or the judge's reply could
not be read. Such questions are left out of that average; unreadable replies are counted as
judge errors, so they do not pass silently.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, computed_field

from evals.golden_set import Author, Category, Style


class Verdict(BaseModel):
    passed: bool | None  # None: the judge's reply could not be read, see reasoning
    reasoning: str
    cost_usd: float
    provider: str | None = None  # who ran the judge model, when a router reports it
    missing_core: list[str] = []  # facts the judge found missing, when its prompt asks for them
    missing_supporting: list[str] = []


def score_of(verdict: Verdict | None) -> float | None:
    if verdict is None or verdict.passed is None:
        return None
    return 1.0 if verdict.passed else 0.0


class AnswerResult(BaseModel):
    id: str
    category: Category
    question: str
    answerable: bool
    answer: str
    answered: bool  # False when the service said it could not find the answer
    cited: list[str]  # "page > heading" of every cited chunk, in order of first use
    # Answerable questions only: was an expected source among the chunks given to the model?
    # Tells a wrong answer caused by retrieval apart from one caused by the answer model.
    context_has_source: bool | None
    error: str | None = None  # e.g. a citation to a source that was not given
    # The answer model returned no text (EmptyCompletionError): the service fails the question,
    # so it scores as a wrong answer, or as a missed refusal, and has nothing to judge.
    empty_answer: bool = False
    faithfulness: Verdict | None = None  # None when not judged
    correctness: Verdict | None = None
    answer_cost_usd: float
    answer_provider: str | None = None  # who ran the answer model, when a router reports it
    # Time of the whole service for this question (retrieval and answer model), in ms.
    answer_latency_ms: float | None = None  # None in older reports
    # Copied from the golden case (v2 labels), None for v1 cases.
    style: Style | None = None
    messy: bool | None = None
    author: Author | None = None

    @computed_field  # type: ignore[prop-decorator]  # mypy does not know pydantic's decorator
    @property
    def faithfulness_score(self) -> float | None:
        if self.empty_answer:
            return None
        if self.error is not None:
            return 0.0
        return score_of(self.faithfulness)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def correctness_score(self) -> float | None:
        if not self.answerable:
            return None
        if self.error is not None or not self.answered:
            return 0.0
        return score_of(self.correctness)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def answered_correctness_score(self) -> float | None:
        """Correctness of the answers given, without "not found": the judge's part alone."""
        if not self.answered:
            return None
        return self.correctness_score

    @computed_field  # type: ignore[prop-decorator]
    @property
    def refusal_score(self) -> float | None:
        if self.answerable:
            return None
        return 0.0 if self.answered or self.empty_answer else 1.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def judge_errors(self) -> int:
        verdicts = (self.faithfulness, self.correctness)
        return sum(1 for verdict in verdicts if verdict is not None and verdict.passed is None)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def judge_cost_usd(self) -> float:
        verdicts = (self.faithfulness, self.correctness)
        return sum(verdict.cost_usd for verdict in verdicts if verdict is not None)


class AnswerScores(BaseModel):
    questions: int
    faithfulness: float | None  # None when no question in the group has this score
    faithfulness_questions: int  # how many questions the average is over
    correctness: float | None
    correctness_questions: int
    # Correctness on answered questions only, and the answerable questions answered "not found".
    # Correctness mixes the two; apart they show whether the judge or the refusals pull it down.
    # Defaults let reports written before these fields existed be read as a baseline.
    answered_correctness: float | None = None
    answered_correctness_questions: int = 0
    refused_answerable: int = 0
    empty_answers: int = 0  # questions the answer model returned no text for
    refusal: float | None
    refusal_questions: int
    judge_errors: int


def percentile(values: Sequence[float], share: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least `share` of values at or below.

    No interpolation, so it is always one of the measured values.
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(share * len(ordered))
    return ordered[max(rank, 1) - 1]


def mean_of(scores: Sequence[float | None]) -> tuple[float | None, int]:
    """The mean of the scores that are not None, and how many there were."""
    scored = [score for score in scores if score is not None]
    if not scored:
        return None, 0
    return sum(scored) / len(scored), len(scored)


def answer_scores_of(results: Sequence[AnswerResult]) -> AnswerScores:
    if not results:
        raise ValueError("no questions to score")
    faithfulness, faithfulness_questions = mean_of([r.faithfulness_score for r in results])
    correctness, correctness_questions = mean_of([r.correctness_score for r in results])
    answered_correctness, answered_correctness_questions = mean_of(
        [r.answered_correctness_score for r in results]
    )
    refusal, refusal_questions = mean_of([r.refusal_score for r in results])
    return AnswerScores(
        questions=len(results),
        faithfulness=faithfulness,
        faithfulness_questions=faithfulness_questions,
        correctness=correctness,
        correctness_questions=correctness_questions,
        answered_correctness=answered_correctness,
        answered_correctness_questions=answered_correctness_questions,
        refused_answerable=sum(
            1 for r in results if r.answerable and not r.answered and not r.empty_answer
        ),
        empty_answers=sum(1 for r in results if r.empty_answer),
        refusal=refusal,
        refusal_questions=refusal_questions,
        judge_errors=sum(result.judge_errors for result in results),
    )


class AnswerReportMetadata(BaseModel):
    """What the numbers depend on, so two reports are only compared when that makes sense."""

    variant: str
    corpus_version: str
    embedding_model: str
    reranker_model: str | None  # None for variants without a reranker
    retrieval_top_k: int
    answer_model: str
    answer_prompt_version: str
    judge_model: str
    judge_effort: str
    # None in reports written before OpenRouter, when both were called directly.
    llm_provider: str | None = None
    judge_provider: str | None = None
    # Links the report to its log file runs/*_<run_id>.jsonl; None in older reports.
    run_id: str | None = None
    rubric_version: str
    rubric_sha256: str
    golden_sha256: str
    git_commit: str
    created_at: str


class AnswerReport(BaseModel):
    metadata: AnswerReportMetadata
    overall: AnswerScores
    by_category: dict[str, AnswerScores]
    by_style: dict[str, AnswerScores] = {}  # empty when the golden set has no v2 labels
    by_messy: dict[str, AnswerScores] = {}
    by_author: dict[str, AnswerScores] = {}
    answer_cost_usd: float  # at list price; the Gemini free tier itself costs nothing
    judge_cost_usd: float
    # Service latency over the questions (nearest-rank percentiles); None in older reports.
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    questions: list[AnswerResult]


@dataclass(frozen=True)
class Change:
    """One score of one question that differs between two reports."""

    id: str
    metric: str
    before: float
    after: float

    @property
    def worse(self) -> bool:
        return self.after < self.before


def changed_questions(baseline: AnswerReport, current: AnswerReport) -> list[Change]:
    """Every score that changed, question by question, in the order of the current report.

    Only questions and scores present in both reports are compared, so an average that went up
    cannot hide a question that went down.
    """
    before_by_id = {result.id: result for result in baseline.questions}
    changes = []
    for result in current.questions:
        before = before_by_id.get(result.id)
        if before is None:
            continue
        pairs = (
            ("faithfulness", before.faithfulness_score, result.faithfulness_score),
            ("correctness", before.correctness_score, result.correctness_score),
            ("refusal", before.refusal_score, result.refusal_score),
        )
        for metric, old, new in pairs:
            if old is not None and new is not None and old != new:
                changes.append(Change(result.id, metric, old, new))
    return changes
