"""Compare judge models from their calibration reports: uv run python -m evals.compare_judges

Free: reads evals/reports/calibration_<rubric>_*.json (one per judge, made by evals.calibrate
on the same labelled answers) and prints a Markdown table, cheapest judge first.

The choice rule was fixed before the runs (docs/decisions.md, DC-18): a judge qualifies when
its correctness kappa is at least that of the judge it would replace (Claude Haiku 5.5, 0.60),
it has at most 2 unreadable replies, and it repeats at least 90% of its correctness verdicts.
The cheapest qualifying judge is chosen. Faithfulness is shown but does not decide: with 2
failing answers in the labels its kappa says little.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evals.calibrate import CalibrationReport
from evals.run_evals import REPORTS_DIR

MIN_CORRECTNESS_KAPPA = 0.60
MAX_JUDGE_ERRORS = 2
MIN_CONSISTENCY = 0.90


@dataclass(frozen=True)
class JudgeRow:
    model: str
    correctness_kappa: float | None
    correctness_low: float | None
    correctness_high: float | None
    correctness_agreement: float
    faithfulness_kappa: float | None
    judge_errors: int  # unreadable replies over both metrics, first repeat
    consistency: float | None  # correctness verdicts repeated on a second run
    cost_per_pass: float  # USD for one pass over the 50 answers

    @classmethod
    def of(cls, report: CalibrationReport) -> "JudgeRow":
        repeats = report.metadata.get("repeats", 1)
        passes = repeats if isinstance(repeats, int) and repeats > 0 else 1
        consistency = report.correctness_consistency
        return cls(
            model=str(report.metadata.get("judge_model")),
            correctness_kappa=report.correctness.kappa,
            correctness_low=report.correctness.kappa_low,
            correctness_high=report.correctness.kappa_high,
            correctness_agreement=report.correctness.agreement,
            faithfulness_kappa=report.faithfulness.kappa,
            judge_errors=report.correctness.judge_errors + report.faithfulness.judge_errors,
            consistency=consistency.same_verdict if consistency is not None else None,
            cost_per_pass=report.judge_cost_usd / passes,
        )


def rows_from(reports_dir: Path, *, rubric_version: str) -> list[JudgeRow]:
    """One row per calibration report of the rubric (human labels only), cheapest first."""
    rows = []
    for path in sorted(reports_dir.glob(f"calibration_{rubric_version}_*.json")):
        if "_vs_" in path.stem:  # compared with other labels, not the human ones
            continue
        report = CalibrationReport.model_validate_json(path.read_text(encoding="utf-8"))
        rows.append(JudgeRow.of(report))
    return sorted(rows, key=lambda row: row.cost_per_pass)


def meets_criterion(row: JudgeRow) -> bool:
    return (
        row.correctness_kappa is not None
        and row.correctness_kappa >= MIN_CORRECTNESS_KAPPA
        and row.judge_errors <= MAX_JUDGE_ERRORS
        and row.consistency is not None
        and row.consistency >= MIN_CONSISTENCY
    )


def format_table(rows: Sequence[JudgeRow]) -> str:
    lines = [
        "| Judge | correctness kappa [95% CI] | agreement | faithfulness kappa "
        "| judge errors | same verdict twice | cost per pass | qualifies |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.model} | {kappa_text(row)} | {row.correctness_agreement:.2f} "
            f"| {number(row.faithfulness_kappa)} | {row.judge_errors} "
            f"| {number(row.consistency)} | ${row.cost_per_pass:.3f} "
            f"| {'yes' if meets_criterion(row) else 'no'} |"
        )
    qualifying = [row for row in rows if meets_criterion(row)]
    chosen = min(qualifying, key=lambda row: row.cost_per_pass).model if qualifying else "none"
    lines += ["", f"Chosen: {chosen} (the cheapest judge that qualifies)"]
    return "\n".join(lines)


def kappa_text(row: JudgeRow) -> str:
    if row.correctness_kappa is None:
        return "undefined"
    if row.correctness_low is None or row.correctness_high is None:
        return f"{row.correctness_kappa:.3f}"
    return f"{row.correctness_kappa:.3f} [{row.correctness_low:.3f}, {row.correctness_high:.3f}]"


def number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare judge models from calibration reports.")
    parser.add_argument("--rubric-version", default="answer_v2")
    args = parser.parse_args(argv)
    rows = rows_from(REPORTS_DIR, rubric_version=args.rubric_version)
    if not rows:
        raise SystemExit(f"no calibration reports for {args.rubric_version} in {REPORTS_DIR}")
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
