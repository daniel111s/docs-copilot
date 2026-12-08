"""The README's result tables, built from the eval reports: uv run python -m evals.readme_tables

Free: reads evals/reports/*.json and prints Markdown, so the numbers in the README are copied
from the reports by a program, not by hand.

- variants: recall@5 and MRR (retrieval_<variant>_<golden>.json) with faithfulness and
  correctness (answers_<variant>_<golden>.json); a missing report leaves its columns empty;
- judge calibration: Cohen's kappa of every calibrated judge against the human labels, with the
  95% bootstrap interval (calibration_*.json), in file name order, so rubric v1 comes first;
- latency: the deployed service as measured by evals.latency_probe (latency_<golden>.json).
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evals.answer_metrics import AnswerReport
from evals.calibrate import CalibrationReport, MetricAgreement
from evals.latency_probe import LatencyReport
from evals.retrieval_metrics import RetrievalReport
from evals.run_evals import REPORTS_DIR

# The three variants SCOPE.md names, then vector_rerank (same ranks as hybrid_rerank, DC-12).
VARIANTS = ("vector", "hybrid", "hybrid_rerank", "vector_rerank")


@dataclass(frozen=True)
class VariantRow:
    variant: str
    recall_at_5: float | None
    mrr: float | None
    faithfulness: float | None
    correctness: float | None


@dataclass(frozen=True)
class KappaRow:
    rubric: str
    judge: str
    faithfulness: MetricAgreement
    correctness: MetricAgreement


def variant_rows(reports_dir: Path, *, variants: Sequence[str], golden: str) -> list[VariantRow]:
    rows = []
    for variant in variants:
        retrieval = read_retrieval(reports_dir / f"retrieval_{variant}_{golden}.json")
        answers = read_answers(reports_dir / f"answers_{variant}_{golden}.json")
        rows.append(
            VariantRow(
                variant=variant,
                recall_at_5=None if retrieval is None else retrieval.overall.recall_at_5,
                mrr=None if retrieval is None else retrieval.overall.mrr,
                faithfulness=None if answers is None else answers.overall.faithfulness,
                correctness=None if answers is None else answers.overall.correctness,
            )
        )
    return rows


def read_retrieval(path: Path) -> RetrievalReport | None:
    if not path.exists():
        return None
    return RetrievalReport.model_validate_json(path.read_text(encoding="utf-8"))


def read_answers(path: Path) -> AnswerReport | None:
    if not path.exists():
        return None
    return AnswerReport.model_validate_json(path.read_text(encoding="utf-8"))


def format_variant_table(rows: Sequence[VariantRow]) -> str:
    lines = [
        "| Variant | recall@5 | MRR | faithfulness | correctness |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        scores = [row.recall_at_5, row.mrr, row.faithfulness, row.correctness]
        lines.append(f"| {row.variant} | " + " | ".join(number(s) for s in scores) + " |")
    return "\n".join(lines)


def kappa_rows(reports_dir: Path) -> list[KappaRow]:
    rows = []
    for path in sorted(reports_dir.glob("calibration_*.json")):
        report = CalibrationReport.model_validate_json(path.read_text(encoding="utf-8"))
        rows.append(
            KappaRow(
                rubric=str(report.metadata.get("rubric_version", "?")),
                judge=str(report.metadata.get("judge_model", "?")),
                faithfulness=report.faithfulness,
                correctness=report.correctness,
            )
        )
    return rows


def format_kappa_table(rows: Sequence[KappaRow]) -> str:
    lines = [
        "| Rubric | Judge | faithfulness kappa [95% CI] | correctness kappa [95% CI] |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.rubric} | {row.judge} | {kappa(row.faithfulness)} | {kappa(row.correctness)} |"
        )
    return "\n".join(lines)


def kappa(agreement: MetricAgreement) -> str:
    if agreement.kappa is None:
        return "-"
    text = f"{agreement.kappa:.2f}"
    if agreement.kappa_low is not None and agreement.kappa_high is not None:
        text += f" [{agreement.kappa_low:.2f}, {agreement.kappa_high:.2f}]"
    return text


def format_latency_table(path: Path) -> str:
    report = LatencyReport.model_validate_json(path.read_text(encoding="utf-8"))
    summary = report.summary
    cost = "-" if summary.mean_cost_usd is None else f"${summary.mean_cost_usd:.4f}"
    return "\n".join(
        [
            "| Requests | p50 | p95 | first request | answer cost per question |",
            "|---|---|---|---|---|",
            f"| {summary.warm_requests} | {milliseconds(summary.p50_ms)} | "
            f"{milliseconds(summary.p95_ms)} | {milliseconds(summary.first_request_ms)} | {cost} |",
        ]
    )


def number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def milliseconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f} ms"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the README result tables.")
    parser.add_argument("--golden", default="golden_v2")
    args = parser.parse_args(argv)

    print(f"## Variants ({args.golden})\n")
    print(format_variant_table(variant_rows(REPORTS_DIR, variants=VARIANTS, golden=args.golden)))
    print("\n## Judge calibration\n")
    print(format_kappa_table(kappa_rows(REPORTS_DIR)))
    latency = REPORTS_DIR / f"latency_{args.golden}.json"
    print("\n## Latency of the deployed service\n")
    print(format_latency_table(latency) if latency.exists() else f"(no {latency} yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
