"""The eval gate: uv run python -m evals.check_thresholds [--base-ref origin/main]

Free: reads the reports a run has just written and evals/thresholds.yaml, and fails (exit 1)
when a metric is below its minimum or above its maximum. It also compares every question with
the same report on the base branch (git show <base-ref>:<path>) and lists the ones that got
worse, even when the averages pass: a retrieval rank that dropped, an answer score that went from
pass to fail. With --summary (in CI: $GITHUB_STEP_SUMMARY) it writes the result as Markdown.
"""

import argparse
import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

DEFAULT_THRESHOLDS = Path("evals/thresholds.yaml")
DEFAULT_BASE_REF = "origin/main"
ANSWER_SCORES = ("faithfulness", "correctness", "refusal")

Kind = Literal["retrieval", "answers"]
# A report as json.loads gives it; values are read with isinstance checks.
Report = dict[str, object]
LoadBaseline = Callable[[Kind, Path], Report | None]


class Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    report: Path
    min: dict[str, float] = {}
    max: dict[str, float] = {}


class Gate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    retrieval: Section
    answers: Section

    def sections(self) -> list[tuple[Kind, Section]]:
        return [("retrieval", self.retrieval), ("answers", self.answers)]


@dataclass(frozen=True)
class Check:
    metric: str
    value: float | None
    bound: str  # ">= 0.680" or "<= 2"
    passed: bool


def load_gate(path: Path) -> Gate:
    return Gate.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def check_metrics(
    overall: dict[str, float | None],
    *,
    minimum: dict[str, float],
    maximum: dict[str, float],
) -> list[Check]:
    """One check per bound. A metric missing from the report fails: it cannot be shown to pass."""
    checks = []
    for metric, low in minimum.items():
        value = overall.get(metric)
        checks.append(Check(metric, value, f">= {low:.3f}", value is not None and value >= low))
    for metric, high in maximum.items():
        value = overall.get(metric)
        checks.append(Check(metric, value, f"<= {high:g}", value is not None and value <= high))
    return checks


def questions_by_id(report: Report) -> dict[str, dict[str, object]]:
    questions = report.get("questions", [])
    assert isinstance(questions, list)
    return {str(q["id"]): q for q in questions if isinstance(q, dict)}


def worse_retrieval(base: Report, head: Report) -> list[str]:
    """Questions whose first relevant chunk is now lower, or no longer found."""
    before = questions_by_id(base)
    lines = []
    for case_id, question in questions_by_id(head).items():
        old = before.get(case_id)
        if old is None:
            continue
        old_rank, new_rank = old.get("rank"), question.get("rank")
        if not isinstance(old_rank, int):
            continue  # it was not found before either
        if new_rank is None:
            lines.append(f"{case_id} rank {old_rank} -> not found")
        elif isinstance(new_rank, int) and new_rank > old_rank:
            lines.append(f"{case_id} rank {old_rank} -> {new_rank}")
    return lines


def worse_answers(base: Report, head: Report) -> list[str]:
    """Answer scores that went down (pass to fail), question by question."""
    before = questions_by_id(base)
    lines = []
    for case_id, question in questions_by_id(head).items():
        old = before.get(case_id)
        if old is None:
            continue
        for name in ANSWER_SCORES:
            old_score = old.get(f"{name}_score")
            new_score = question.get(f"{name}_score")
            if (
                isinstance(old_score, int | float)
                and isinstance(new_score, int | float)
                and new_score < old_score
            ):
                lines.append(f"{case_id} {name} {old_score:.0f} -> {new_score:.0f}")
    return lines


def overall_of(report: Report) -> dict[str, float | None]:
    overall = report.get("overall", {})
    assert isinstance(overall, dict)
    return {
        str(key): float(value) if isinstance(value, int | float) else None
        for key, value in overall.items()
    }


def baseline_from_git(base_ref: str) -> LoadBaseline:
    """Reads a report as it is on the base branch; None when it is not there."""

    def load(kind: Kind, path: Path) -> Report | None:
        shown = subprocess.run(
            ["git", "show", f"{base_ref}:{path.as_posix()}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if shown.returncode != 0:
            return None
        loaded: Report = json.loads(shown.stdout)
        return loaded

    return load


def format_summary(results: list[tuple[Kind, list[Check], list[str] | None]]) -> str:
    passed = all(check.passed for _, checks, _ in results for check in checks)
    lines = [
        f"## Eval gate: {'passed' if passed else 'failed'}",
        "",
        "| Evals | Metric | Value | Threshold | Result |",
        "|---|---|---|---|---|",
    ]
    for kind, checks, _ in results:
        for check in checks:
            value = "missing" if check.value is None else f"{check.value:.3f}"
            result = "pass" if check.passed else "fail"
            lines.append(f"| {kind} | {check.metric} | {value} | {check.bound} | {result} |")
    for kind, _, worse in results:
        lines += ["", f"### {kind}: questions worse than on the base branch"]
        if worse is None:
            lines.append("No baseline report on the base branch.")
        elif not worse:
            lines.append("None.")
        else:
            lines += [f"- {line}" for line in worse]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, *, load_baseline: LoadBaseline | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check eval reports against the thresholds.")
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--base-ref", default=DEFAULT_BASE_REF)
    parser.add_argument("--summary", type=Path, help="also write the Markdown summary here")
    args = parser.parse_args(argv)
    load = load_baseline or baseline_from_git(args.base_ref)

    gate = load_gate(args.thresholds)
    results: list[tuple[Kind, list[Check], list[str] | None]] = []
    for kind, section in gate.sections():
        report: Report = json.loads(section.report.read_text(encoding="utf-8"))
        checks = check_metrics(overall_of(report), minimum=section.min, maximum=section.max)
        base = load(kind, section.report)
        compare = worse_retrieval if kind == "retrieval" else worse_answers
        results.append((kind, checks, compare(base, report) if base is not None else None))

    summary = format_summary(results)
    print(summary)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as file:
            file.write(summary)
    return 0 if all(check.passed for _, checks, _ in results for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
