"""Calibrate the judge against the human labels: uv run python -m evals.calibrate

Grades the frozen calibration answers (evals/calibration/answers_v1.jsonl) with the configured
judge (JUDGE_MODEL, ...) and a rubric, and compares its verdicts with the labels written by hand
(labels_v1.jsonl): Cohen's kappa with a bootstrap interval, plain agreement, the four kinds of
(dis)agreement, and every disagreement with the judge's reasoning and the labeller's note.

--repeats 2 grades everything twice and reports how often the judge gives the same verdict to
the same answer: its consistency, since it cannot be made deterministic (no temperature). The
agreement uses the first repeat.

Paid: two judge calls per answer and repeat. The report goes to
evals/reports/calibration_<rubric>_<judge model>.json.
"""

import argparse
import asyncio
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

from pydantic import BaseModel

from docs_copilot.config import JudgeEffort, Settings, get_settings
from docs_copilot.generation.llm_client import (
    Completion,
    EmptyCompletionError,
    LLMClient,
    open_judge_client,
)
from docs_copilot.logging_setup import log_event, request_context
from docs_copilot.run_context import git_state, logged_run
from evals.agreement import bootstrap_kappa_interval, cohens_kappa, confusion_of
from evals.answer_metrics import Verdict
from evals.calibration_set import (
    ANSWERS_FILE,
    LABELS_FILE,
    CalibrationCase,
    HumanLabel,
    labels_by_id,
    load_jsonl,
)
from evals.judge import Judge, load_rubric
from evals.run_answer_evals import DEFAULT_RUBRIC
from evals.run_evals import REPORTS_DIR

logger = logging.getLogger(__name__)

SEED = 17  # for the bootstrap interval


class CaseResult(BaseModel):
    id: str
    case_id: str
    human_faithfulness: str
    human_correctness: str
    human_note: str
    faithfulness: list[Verdict]  # one per repeat
    correctness: list[Verdict]


class MetricAgreement(BaseModel):
    answers: int  # with a readable verdict; judge errors are left out
    judge_errors: int
    kappa: float | None  # None when undefined: both gave one verdict to everything
    kappa_low: float | None  # 95% bootstrap interval
    kappa_high: float | None
    agreement: float
    both_pass: int
    both_fail: int
    judge_pass_human_fail: int  # the judge let a bad answer through
    judge_fail_human_pass: int  # the judge failed a good answer
    human_pass_rate: float
    judge_pass_rate: float


class Consistency(BaseModel):
    """The judge against itself: the same answers graded twice."""

    answers: int
    same_verdict: float
    kappa: float | None


class CalibrationReport(BaseModel):
    metadata: dict[str, object]
    faithfulness: MetricAgreement
    correctness: MetricAgreement
    faithfulness_consistency: Consistency | None = None  # with --repeats 2 or more
    correctness_consistency: Consistency | None = None
    judge_cost_usd: float
    cases: list[CaseResult]


async def grade_all(
    cases: Sequence[CalibrationCase],
    labels: dict[str, HumanLabel],
    judge: Judge,
    *,
    repeats: int,
) -> list[CaseResult]:
    missing = [case.id for case in cases if case.id not in labels]
    if missing:
        raise ValueError(f"answers without a human label: {', '.join(missing)}")
    results = []
    for case in cases:
        with request_context(case.id):
            faithfulness = []
            correctness = []
            for _ in range(repeats):
                faithfulness.append(
                    await verdict_or_error(
                        judge.grade_faithfulness(case.question, case.chunks(), case.answer)
                    )
                )
                correctness.append(
                    await verdict_or_error(
                        judge.grade_correctness(case.question, case.reference_answer, case.answer)
                    )
                )
        label = labels[case.id]
        results.append(
            CaseResult(
                id=case.id,
                case_id=case.case_id,
                human_faithfulness=label.faithfulness,
                human_correctness=label.correctness,
                human_note=label.note,
                faithfulness=faithfulness,
                correctness=correctness,
            )
        )
        log_event(logger, "calibration.case", id=case.id)
    return results


async def verdict_or_error(grading: Awaitable[Verdict]) -> Verdict:
    """A reply without text counts against the judge as an error; other failures (a bad key,
    retries used up) still stop the run, since they say nothing about the judge."""
    try:
        return await grading
    except EmptyCompletionError as error:
        return Verdict(passed=None, reasoning=f"judge call failed: {error}", cost_usd=0.0)


class PacedClient:
    """Wraps an LLMClient so calls start at least 60 / requests_per_minute seconds apart,
    for providers that limit a new account's requests per minute."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        requests_per_minute: int,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.inner = inner
        self.interval = 60.0 / requests_per_minute
        self.monotonic = monotonic
        self.sleep = sleep
        self.last_start: float | None = None

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        if self.last_start is not None:
            wait = self.last_start + self.interval - self.monotonic()
            if wait > 0:
                await self.sleep(wait)
        self.last_start = self.monotonic()
        return await self.inner.complete(
            system=system, prompt=prompt, max_output_tokens=max_output_tokens
        )


def agreement_of(pairs: Sequence[tuple[Verdict, str]], *, seed: int) -> MetricAgreement:
    """Agreement of judge verdicts with human labels ("pass" or "fail")."""
    scored = [(v.passed, human == "pass") for v, human in pairs if v.passed is not None]
    judge = [judge_passed for judge_passed, _ in scored]
    human = [human_passed for _, human_passed in scored]
    confusion = confusion_of(judge, human)
    kappa = cohens_kappa(judge, human)
    low, high = (None, None)
    if kappa is not None:
        low, high = bootstrap_kappa_interval(judge, human, seed=seed)
    return MetricAgreement(
        answers=len(scored),
        judge_errors=len(pairs) - len(scored),
        kappa=kappa,
        kappa_low=low,
        kappa_high=high,
        agreement=confusion.agreement,
        both_pass=confusion.both_pass,
        both_fail=confusion.both_fail,
        judge_pass_human_fail=confusion.judge_pass_human_fail,
        judge_fail_human_pass=confusion.judge_fail_human_pass,
        human_pass_rate=sum(human) / len(human),
        judge_pass_rate=sum(judge) / len(judge),
    )


def consistency_of(runs: Sequence[Sequence[Verdict]]) -> Consistency | None:
    """Repeat 1 against repeat 2, for answers where both replies could be read."""
    pairs = [
        (first.passed, second.passed)
        for first, second, *_ in (run for run in runs if len(run) >= 2)
        if first.passed is not None and second.passed is not None
    ]
    if not pairs:
        return None
    first = [a for a, _ in pairs]
    second = [b for _, b in pairs]
    return Consistency(
        answers=len(pairs),
        same_verdict=confusion_of(first, second).agreement,
        kappa=cohens_kappa(first, second),
    )


def build_calibration_report(
    results: list[CaseResult], *, metadata: dict[str, object], seed: int
) -> CalibrationReport:
    return CalibrationReport(
        metadata=metadata,
        faithfulness=agreement_of(
            [(r.faithfulness[0], r.human_faithfulness) for r in results], seed=seed
        ),
        correctness=agreement_of(
            [(r.correctness[0], r.human_correctness) for r in results], seed=seed
        ),
        faithfulness_consistency=consistency_of([r.faithfulness for r in results]),
        correctness_consistency=consistency_of([r.correctness for r in results]),
        judge_cost_usd=sum(v.cost_usd for r in results for v in [*r.faithfulness, *r.correctness]),
        cases=results,
    )


def format_calibration_summary(report: CalibrationReport) -> str:
    lines = [
        f"Judge {report.metadata.get('judge_model')}, rubric "
        f"{report.metadata.get('rubric_version')}, labels by "
        f"{report.metadata.get('labellers')}, cost ${report.judge_cost_usd:.4f}"
    ]
    for name in ("faithfulness", "correctness"):
        metric: MetricAgreement = getattr(report, name)
        kappa = "undefined" if metric.kappa is None else f"{metric.kappa:.3f}"
        interval = (
            f" [{metric.kappa_low:.3f}, {metric.kappa_high:.3f}]"
            if metric.kappa_low is not None and metric.kappa_high is not None
            else ""
        )
        lines.append(
            f"{name}: kappa {kappa}{interval}, agreement {metric.agreement:.3f} "
            f"on {metric.answers} answers, judge errors {metric.judge_errors}; "
            f"both pass {metric.both_pass}, both fail {metric.both_fail}, "
            f"judge pass/human fail {metric.judge_pass_human_fail}, "
            f"judge fail/human pass {metric.judge_fail_human_pass}"
        )
        consistency: Consistency | None = getattr(report, f"{name}_consistency")
        if consistency is not None:
            lines.append(
                f"  same verdict on a second run: {consistency.same_verdict:.3f} "
                f"of {consistency.answers}"
            )
    lines.append("Disagreements:")
    for result in report.cases:
        for name, verdict, human in (
            ("faithfulness", result.faithfulness[0], result.human_faithfulness),
            ("correctness", result.correctness[0], result.human_correctness),
        ):
            if verdict.passed is None:
                lines.append(f"  {result.id} {name}: judge error: {verdict.reasoning[:200]}")
                continue
            judge_says = "pass" if verdict.passed else "fail"
            if judge_says != human:
                note = f" (note: {result.human_note})" if result.human_note else ""
                lines.append(
                    f"  {result.id} {name}: judge {judge_says}, human {human}: "
                    f"{verdict.reasoning}{note}"
                )
    return "\n".join(lines)


def report_path(rubric_version: str, judge_model: str, labels: Path = LABELS_FILE) -> Path:
    """calibration_<rubric>_<judge>.json for the human labels; other labels add their name."""
    name = f"calibration_{rubric_version}_{judge_model.replace('/', '_')}"
    if labels != LABELS_FILE:
        name += f"_vs_{labels.stem}"
    return REPORTS_DIR / f"{name}.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def judge_settings(
    base: Settings,
    *,
    model: str | None,
    routing_provider: str | None,
    effort: JudgeEffort | None,
) -> Settings:
    """The settings with the judge flags applied, so a model is tried without editing .env.

    An empty routing provider means: do not pin one (OpenRouter chooses).
    """
    update: dict[str, object] = {}
    if model is not None:
        update["judge_model"] = model
    if routing_provider is not None:
        update["judge_routing_provider"] = routing_provider or None
    if effort is not None:
        update["judge_effort"] = effort
    return base.model_copy(update=update)


async def run_judge(
    settings: Settings,
    cases: list[CalibrationCase],
    labels: dict[str, HumanLabel],
    rubric_path: Path,
    repeats: int,
    requests_per_minute: int | None = None,
) -> list[CaseResult]:
    async with open_judge_client(settings) as judge_llm:
        llm: LLMClient = judge_llm
        if requests_per_minute is not None:
            llm = PacedClient(judge_llm, requests_per_minute=requests_per_minute)
        judge = Judge(
            llm,
            load_rubric(rubric_path),
            settings.prompts_dir,
            max_output_tokens=settings.judge_max_output_tokens,
        )
        return await grade_all(cases, labels, judge, repeats=repeats)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate the judge against human labels.")
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 4))
    parser.add_argument(
        "--labels", type=Path, default=LABELS_FILE, help="the labels to compare the judge with"
    )
    parser.add_argument("--judge-model", help="OpenRouter model id, instead of JUDGE_MODEL")
    parser.add_argument("--judge-routing-provider", help="provider slug to pin, empty for none")
    parser.add_argument("--judge-effort", choices=get_args(JudgeEffort))
    parser.add_argument(
        "--requests-per-minute", type=int, help="space the judge calls out to stay under a limit"
    )
    args = parser.parse_args(argv)

    settings = judge_settings(
        get_settings(),
        model=args.judge_model,
        routing_provider=args.judge_routing_provider,
        effort=args.judge_effort,
    )
    rubric = load_rubric(args.rubric)
    cases = load_jsonl(ANSWERS_FILE, CalibrationCase)
    labels = labels_by_id(load_jsonl(args.labels, HumanLabel))
    missing = [case.id for case in cases if case.id not in labels]
    if missing:  # checked before the paid calls
        raise SystemExit(f"{len(missing)} answers have no label yet: {', '.join(missing)}")

    metadata: dict[str, object] = {
        "judge_provider": settings.judge_provider,
        "judge_model": settings.judge_model,
        "judge_routing_provider": settings.judge_routing_provider,
        "judge_effort": settings.judge_effort,
        "rubric_version": rubric.version,
        "rubric_sha256": sha256_of(args.rubric),
        "answers_sha256": sha256_of(ANSWERS_FILE),
        "labels_file": str(args.labels),
        "labels_sha256": sha256_of(args.labels),
        "labellers": sorted({label.labeller for label in labels.values()}),
        "repeats": args.repeats,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    } | git_state()
    with logged_run("calibration", settings, **metadata) as run:
        results = asyncio.run(
            run_judge(settings, cases, labels, args.rubric, args.repeats, args.requests_per_minute)
        )
        report = build_calibration_report(
            results, metadata=metadata | {"run_id": run.run_id}, seed=SEED
        )
        path = report_path(rubric.version, settings.judge_model, args.labels)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        log_event(
            logger,
            "calibration.done",
            report=path,
            faithfulness_kappa=report.faithfulness.kappa,
            correctness_kappa=report.correctness.kappa,
        )
    print(format_calibration_summary(report))
    print(f"Report: {path}")
    print(f"Run log: {run.file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
