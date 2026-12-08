"""Compare two retrieval variants question by question: uv run python -m evals.compare_variants

Free: reads the committed reports of both variants (retrieval_<variant>_<golden>.json and
answers_<variant>_<golden>.json) and prints, for recall@5, MRR, faithfulness and correctness,
both means over the questions scored in both, the difference and its 95% paired bootstrap
interval (evals/bootstrap.py), then the questions that got worse.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from evals.answer_metrics import AnswerReport, AnswerResult
from evals.bootstrap import paired_bootstrap, paired_scores
from evals.retrieval_metrics import QuestionResult, RetrievalReport
from evals.run_evals import REPORTS_DIR

SEED = 2026

RETRIEVAL_METRICS: dict[str, Callable[[QuestionResult], float | None]] = {
    "recall_at_5": lambda question: question.recall_at_5,
    "mrr": lambda question: question.reciprocal_rank,
}
ANSWER_METRICS: dict[str, Callable[[AnswerResult], float | None]] = {
    "faithfulness": lambda question: question.faithfulness_score,
    "correctness": lambda question: question.correctness_score,
}


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    pairs: int
    baseline_mean: float
    candidate_mean: float
    difference: float
    low: float
    high: float


def metric_scores(
    reports_dir: Path, variant: str, golden: str
) -> dict[str, dict[str, float | None]]:
    """For every metric: question id -> score (None where the metric does not apply)."""
    retrieval_path = reports_dir / f"retrieval_{variant}_{golden}.json"
    answers_path = reports_dir / f"answers_{variant}_{golden}.json"
    retrieval = RetrievalReport.model_validate_json(retrieval_path.read_text())
    answers = AnswerReport.model_validate_json(answers_path.read_text())
    scores: dict[str, dict[str, float | None]] = {}
    for name, retrieval_score in RETRIEVAL_METRICS.items():
        scores[name] = {q.id: retrieval_score(q) for q in retrieval.questions}
    for name, answer_score in ANSWER_METRICS.items():
        scores[name] = {q.id: answer_score(q) for q in answers.questions}
    return scores


def compare_variants(
    reports_dir: Path, baseline: str, candidate: str, *, golden: str, seed: int = SEED
) -> list[MetricComparison]:
    before = metric_scores(reports_dir, baseline, golden)
    after = metric_scores(reports_dir, candidate, golden)
    rows = []
    for metric in before:
        result = paired_bootstrap(paired_scores(before[metric], after[metric]), seed=seed)
        rows.append(
            MetricComparison(
                metric,
                result.pairs,
                result.baseline_mean,
                result.candidate_mean,
                result.difference,
                result.low,
                result.high,
            )
        )
    return rows


def worse_questions(
    reports_dir: Path, baseline: str, candidate: str, *, golden: str
) -> dict[str, list[str]]:
    """For every metric, the ids of the questions where the candidate scored lower."""
    before = metric_scores(reports_dir, baseline, golden)
    after = metric_scores(reports_dir, candidate, golden)
    return {
        metric: [qid for qid, old, new in paired_scores(before[metric], after[metric]) if new < old]
        for metric in before
    }


def format_comparison(rows: Sequence[MetricComparison], *, baseline: str, candidate: str) -> str:
    lines = [
        f"| Metric | Pairs | {baseline} | {candidate} | Difference | 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.metric} | {row.pairs} | {row.baseline_mean:.3f} | {row.candidate_mean:.3f}"
            f" | {row.difference:+.3f} | [{row.low:+.3f}, {row.high:+.3f}] |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two variants with a paired bootstrap.")
    parser.add_argument("--baseline", default="vector")
    parser.add_argument("--candidate", default="vector_rerank")
    parser.add_argument("--golden", default="golden_v2", help="report suffix, e.g. golden_v2")
    args = parser.parse_args()
    rows = compare_variants(REPORTS_DIR, args.baseline, args.candidate, golden=args.golden)
    print(format_comparison(rows, baseline=args.baseline, candidate=args.candidate))
    worse = worse_questions(REPORTS_DIR, args.baseline, args.candidate, golden=args.golden)
    for metric, ids in worse.items():
        print(f"worse {metric}: {', '.join(ids) if ids else 'none'}")


if __name__ == "__main__":
    main()
