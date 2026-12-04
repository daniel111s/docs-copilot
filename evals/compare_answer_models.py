"""Compare answer models from their eval reports: uv run python -m evals.compare_answer_models

Free: reads evals/reports/answers_<variant>_<golden>*.json (the baseline report of the default
model and one report per other model, made by run_answer_evals --llm-model ...) and prints a
Markdown table, cheapest model first.

The rule was fixed before the runs (docs/decisions.md, DC-19). A model qualifies when it never
answers a question the docs do not answer (refusal 1.0), its faithfulness is at least 0.95, its
correctness at least 0.67 (Gemini Flash-Lite with the Qwen judge, 0.696, minus run-to-run
noise) and its p95 service latency at most 4 s. The cheapest qualifying model per question wins.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evals.answer_metrics import AnswerReport
from evals.run_evals import REPORTS_DIR

MIN_REFUSAL = 1.0
MIN_FAITHFULNESS = 0.95
MIN_CORRECTNESS = 0.67
MAX_P95_MS = 4000.0


@dataclass(frozen=True)
class ModelRow:
    model: str
    correctness: float | None
    answered_correctness: float | None
    faithfulness: float | None
    refusal: float | None
    refused_answerable: int  # answerable questions answered "not found"
    p50_ms: float | None
    p95_ms: float | None
    cost_per_question: float  # USD for answers only, as billed

    @classmethod
    def of(cls, report: AnswerReport) -> "ModelRow":
        scores = report.overall
        return cls(
            model=report.metadata.answer_model,
            correctness=scores.correctness,
            answered_correctness=scores.answered_correctness,
            faithfulness=scores.faithfulness,
            refusal=scores.refusal,
            refused_answerable=scores.refused_answerable,
            p50_ms=report.latency_p50_ms,
            p95_ms=report.latency_p95_ms,
            cost_per_question=report.answer_cost_usd / scores.questions,
        )


def rows_from(reports_dir: Path, *, variant: str, golden: str) -> list[ModelRow]:
    """The baseline and every other model's report for one variant and golden set."""
    paths = [reports_dir / f"answers_{variant}_{golden}.json"]
    paths += sorted(reports_dir.glob(f"answers_{variant}_{golden}_*.json"))
    rows = [
        ModelRow.of(AnswerReport.model_validate_json(path.read_text(encoding="utf-8")))
        for path in paths
        if path.exists()
    ]
    return sorted(rows, key=lambda row: row.cost_per_question)


def meets_criterion(row: ModelRow) -> bool:
    return (
        row.refusal is not None
        and row.refusal >= MIN_REFUSAL
        and row.faithfulness is not None
        and row.faithfulness >= MIN_FAITHFULNESS
        and row.correctness is not None
        and row.correctness >= MIN_CORRECTNESS
        and row.p95_ms is not None
        and row.p95_ms <= MAX_P95_MS
    )


def format_table(rows: Sequence[ModelRow]) -> str:
    lines = [
        "| Answer model | correctness | on answered | faithfulness | refusal "
        "| not found on answerable | p50 / p95 ms | cost per question | qualifies |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.model} | {number(row.correctness)} | {number(row.answered_correctness)} "
            f"| {number(row.faithfulness)} | {number(row.refusal)} | {row.refused_answerable} "
            f"| {milliseconds(row.p50_ms)} / {milliseconds(row.p95_ms)} "
            f"| ${row.cost_per_question:.5f} | {'yes' if meets_criterion(row) else 'no'} |"
        )
    qualifying = [row for row in rows if meets_criterion(row)]
    chosen = min(qualifying, key=lambda row: row.cost_per_question).model if qualifying else "none"
    lines += ["", f"Chosen: {chosen} (the cheapest answer model that qualifies)"]
    return "\n".join(lines)


def number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def milliseconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare answer models from eval reports.")
    parser.add_argument("--variant", default="vector")
    parser.add_argument("--golden", default="golden_v2")
    args = parser.parse_args(argv)
    rows = rows_from(REPORTS_DIR, variant=args.variant, golden=args.golden)
    if not rows:
        raise SystemExit(f"no answer reports for {args.variant} on {args.golden}")
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
