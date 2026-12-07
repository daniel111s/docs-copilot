"""Answer evals on the golden set: uv run python -m evals.run_answer_evals --variant vector

For every golden case it runs the whole service (retrieval, answer model, citation check), then
grades the answer with the LLM judge (evals/judge.py, metrics in evals/answer_metrics.py), and
writes a report to evals/reports/answers_<variant>_<golden>.json with every answer and verdict.

Paid, ask first. Per question: one embedding call (and one rerank call in the *_rerank
variants), one answer call (Gemini, free tier) and up to two judge calls (Claude Haiku).

With --baseline <report> it also lists the questions whose scores changed against an earlier
report, the ones that got worse first.
"""

import argparse
import asyncio
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import get_args

import httpx
import psycopg

from docs_copilot.config import ReasoningEffort, RetrievalVariant, Settings, get_settings
from docs_copilot.embeddings import create_query_embedder
from docs_copilot.generation.answer import AskResult, answer_question
from docs_copilot.generation.citations import InvalidCitationError
from docs_copilot.generation.llm_client import (
    EmptyCompletionError,
    create_llm_client,
    open_judge_client,
)
from docs_copilot.generation.prompt import load_prompt
from docs_copilot.logging_setup import log_event, request_context
from docs_copilot.retrieval.rerank import create_reranker
from docs_copilot.retrieval.variants import retrieve_with_variant, uses_reranker
from docs_copilot.run_context import logged_run
from evals.answer_metrics import (
    AnswerReport,
    AnswerReportMetadata,
    AnswerResult,
    AnswerScores,
    Change,
    answer_scores_of,
    changed_questions,
    percentile,
)
from evals.golden_set import GoldenCase, load_golden
from evals.judge import Judge, Rubric, load_rubric
from evals.retrieval_metrics import first_relevant_rank
from evals.run_evals import (
    HTTP_TIMEOUT_SECONDS,
    REPORTS_DIR,
    VARIANTS,
    current_commit,
    label_of,
    sha256_of_file,
)

DEFAULT_GOLDEN = Path("evals/golden/golden_v2.jsonl")
DEFAULT_RUBRIC = Path("evals/rubrics/answer_v2.yaml")

# The service under test: question in, answer with its context out.
AnswerService = Callable[[str], Awaitable[AskResult]]

logger = logging.getLogger(__name__)


async def evaluate_answers(
    cases: Sequence[GoldenCase], answer: AnswerService, judge: Judge
) -> list[AnswerResult]:
    """Answer and grade every case, one at a time, in golden order."""
    results = []
    for case in cases:
        # The case id tags every line logged for this case: its LLM calls, ask.done, eval.case.
        with request_context(case.id):
            result = await evaluate_case(case, answer, judge)
            log_eval_case(result)
        results.append(result)
    return results


def log_eval_case(result: AnswerResult) -> None:
    """Scores and cost of one case. Answer text and the judge's reasons are in the report."""
    log_event(
        logger,
        "eval.case",
        case_id=result.id,
        answered=result.answered,
        context_has_source=result.context_has_source,
        faithfulness_score=result.faithfulness_score,
        correctness_score=result.correctness_score,
        refusal_score=result.refusal_score,
        judge_errors=result.judge_errors,
        answer_cost_usd=result.answer_cost_usd,
        judge_cost_usd=result.judge_cost_usd,
    )


async def evaluate_case(case: GoldenCase, answer: AnswerService, judge: Judge) -> AnswerResult:
    started = time.perf_counter()
    try:
        asked = await answer(case.question)
    except EmptyCompletionError as error:
        # Counted against the service instead of stopping the whole run.
        return AnswerResult(
            **labels_of(case),
            answer="",
            answered=False,
            cited=[],
            context_has_source=None,
            error=str(error),
            empty_answer=True,
            answer_cost_usd=0.0,
        )
    except InvalidCitationError as error:
        return AnswerResult(
            **labels_of(case),
            answer="",
            answered=True,
            cited=[],
            context_has_source=None,
            error=str(error),
            answer_cost_usd=0.0,
        )

    latency_ms = (time.perf_counter() - started) * 1000  # before the judge, which is not service
    text = asked.answer.text
    faithfulness = None
    correctness = None
    if asked.answer.answered:
        faithfulness = await judge.grade_faithfulness(case.question, asked.chunks, text)
        if case.answerable:
            correctness = await judge.grade_correctness(case.question, case.expected_answer, text)

    context_has_source = None
    if case.answerable:
        context_has_source = first_relevant_rank(case, asked.chunks) is not None

    return AnswerResult(
        **labels_of(case),
        answer=text,
        answered=asked.answer.answered,
        cited=[label_of(citation.chunk) for citation in asked.answer.citations],
        context_has_source=context_has_source,
        faithfulness=faithfulness,
        correctness=correctness,
        answer_cost_usd=asked.completion.cost_usd if asked.completion is not None else 0.0,
        answer_provider=asked.completion.provider if asked.completion is not None else None,
        answer_latency_ms=round(latency_ms, 1),
    )


def labels_of(case: GoldenCase) -> dict[str, object]:
    """The fields an AnswerResult copies from its golden case."""
    return {
        "id": case.id,
        "category": case.category,
        "question": case.question,
        "answerable": case.answerable,
        "style": case.style,
        "messy": case.messy,
        "author": case.author,
    }


def build_report(metadata: AnswerReportMetadata, results: list[AnswerResult]) -> AnswerReport:
    return AnswerReport(
        metadata=metadata,
        overall=answer_scores_of(results),
        by_category=scores_by(results, lambda result: result.category.value),
        by_style=scores_by(results, lambda result: result.style),
        by_messy=scores_by(results, messy_label),
        by_author=scores_by(results, lambda result: result.author),
        answer_cost_usd=sum(result.answer_cost_usd for result in results),
        judge_cost_usd=sum(result.judge_cost_usd for result in results),
        latency_p50_ms=percentile(latencies_of(results), 0.50),
        latency_p95_ms=percentile(latencies_of(results), 0.95),
        questions=results,
    )


def scores_by(
    results: list[AnswerResult], label: Callable[[AnswerResult], str | None]
) -> dict[str, AnswerScores]:
    """Scores per group of questions with the same label. Questions with no label are left out."""
    groups: dict[str, list[AnswerResult]] = defaultdict(list)
    for result in results:
        key = label(result)
        if key is not None:
            groups[key].append(result)
    return {key: answer_scores_of(group) for key, group in sorted(groups.items())}


def messy_label(result: AnswerResult) -> str | None:
    if result.messy is None:
        return None
    return "messy" if result.messy else "clean"


def latencies_of(results: list[AnswerResult]) -> list[float]:
    return [r.answer_latency_ms for r in results if r.answer_latency_ms is not None]


def report_path(
    variant: str,
    golden: Path,
    *,
    answer_model: str | None = None,
    answer_prompt: str | None = None,
) -> Path:
    """answers_<variant>_<golden>.json for the default answer model and prompt (the baseline);
    another model or prompt version adds its name, so trying one never replaces the baseline."""
    name = f"answers_{variant}_{golden.stem}"
    default_model = Settings.model_fields["llm_model"].default
    if answer_model is not None and answer_model != default_model:
        name += f"_{answer_model.replace('/', '_')}"
    default_prompt = Settings.model_fields["answer_prompt_version"].default
    if answer_prompt is not None and answer_prompt != default_prompt:
        name += f"_{answer_prompt}"
    return REPORTS_DIR / f"{name}.json"


def llm_settings(
    base: Settings,
    *,
    model: str | None,
    routing_provider: str | None,
    effort: ReasoningEffort | None,
    prompt: str | None = None,
) -> Settings:
    """The settings with the answer model flags applied; empty routing means no pinning."""
    update: dict[str, object] = {}
    if prompt is not None:
        update["answer_prompt_version"] = prompt
    if model is not None:
        update["llm_model"] = model
    if routing_provider is not None:
        update["llm_routing_provider"] = routing_provider or None
    if effort is not None:
        update["llm_reasoning_effort"] = effort
    return base.model_copy(update=update)


def write_report(path: Path, report: AnswerReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def format_summary(report: AnswerReport, changes: list[Change] | None) -> str:
    lines = [
        f"Variant {report.metadata.variant}: {format_scores(report.overall)}",
        f"Ran on: answers {providers_of([r.answer_provider for r in report.questions])}, "
        f"judge {providers_of(judge_providers(report.questions))}",
        f"Cost at list price: answers ${report.answer_cost_usd:.4f}, "
        f"judge ${report.judge_cost_usd:.4f}",
        f"Answer model {report.metadata.answer_model}, service latency p50 "
        f"{report.latency_p50_ms} ms, p95 {report.latency_p95_ms} ms",
    ]
    groups = {
        "category": report.by_category,
        "style": report.by_style,
        "messy": report.by_messy,
        "author": report.by_author,
    }
    for name, scores_per_label in groups.items():
        if scores_per_label:
            lines.append(f"By {name}:")
            lines.extend(
                f"  {label:<14} {format_scores(s)}" for label, s in scores_per_label.items()
            )
    lines.extend(format_failures(report.questions))
    if changes is not None:
        worse = [change for change in changes if change.worse]
        better = [change for change in changes if not change.worse]
        lines.append(f"Worse than the baseline ({len(worse)}):")
        lines.extend(format_change(change) for change in worse)
        lines.append(f"Better than the baseline ({len(better)}):")
        lines.extend(format_change(change) for change in better)
    return "\n".join(lines)


def judge_providers(results: list[AnswerResult]) -> list[str | None]:
    verdicts = [verdict for r in results for verdict in (r.faithfulness, r.correctness)]
    return [verdict.provider for verdict in verdicts if verdict is not None]


def providers_of(names: list[str | None]) -> str:
    """How many calls each provider ran, e.g. "Anthropic x112"; "direct" when none is known."""
    counts = Counter(name or "direct" for name in names)
    return ", ".join(f"{name} x{count}" for name, count in counts.most_common()) or "none"


def format_scores(scores: AnswerScores) -> str:
    parts = [f"{scores.questions} questions"]
    for name, value, count in (
        ("faithfulness", scores.faithfulness, scores.faithfulness_questions),
        ("correctness", scores.correctness, scores.correctness_questions),
        ("on answered", scores.answered_correctness, scores.answered_correctness_questions),
        ("refusal", scores.refusal, scores.refusal_questions),
    ):
        if value is not None:
            parts.append(f"{name} {value:.3f} ({count})")
    if scores.refused_answerable:
        parts.append(f"not found on answerable {scores.refused_answerable}")
    if scores.empty_answers:
        parts.append(f"empty answers {scores.empty_answers}")
    if scores.judge_errors:
        parts.append(f"judge errors {scores.judge_errors}")
    return ", ".join(parts)


def format_failures(results: list[AnswerResult]) -> list[str]:
    """One line per failed score, with the judge's reason, so a failure can be checked by hand."""
    lines = ["Failed or unreadable:"]
    for result in results:
        if result.empty_answer:
            lines.append(f"  {result.id} empty answer: {result.error}")
            continue
        if result.error is not None:
            lines.append(f"  {result.id} error: {result.error}")
            continue
        if result.refusal_score == 0.0:
            lines.append(f"  {result.id} refusal: answered a question the docs do not answer")
        if result.correctness_score == 0.0 and not result.answered:
            lines.append(f"  {result.id} correctness: said not found")
        for metric, verdict in (
            ("faithfulness", result.faithfulness),
            ("correctness", result.correctness),
        ):
            if verdict is not None and verdict.passed is not True:
                outcome = "" if verdict.passed is False else " (judge error)"
                lines.append(f"  {result.id} {metric}{outcome}: {verdict.reasoning}")
    return lines


def format_change(change: Change) -> str:
    return f"  {change.id} {change.metric} {change.before:.0f} -> {change.after:.0f}"


async def run_variant(
    settings: Settings, variant: RetrievalVariant, cases: list[GoldenCase], rubric: Rubric
) -> list[AnswerResult]:
    system_prompt = load_prompt(settings.prompts_dir, settings.answer_prompt_version)
    async with (
        httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as http,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
        open_judge_client(settings) as judge_llm,
    ):
        retrieve = partial(
            retrieve_with_variant,
            variant,
            connection,
            create_query_embedder(settings, http),
            create_reranker(settings, http),
            corpus_version=settings.spring_boot_version,
            k=settings.retrieval_top_k,
        )
        answer = partial(
            answer_question,
            retrieve=retrieve,
            llm=create_llm_client(settings, http),
            system_prompt=system_prompt,
            max_output_tokens=settings.llm_max_output_tokens,
        )
        judge = Judge(
            judge_llm,
            rubric,
            settings.prompts_dir,
            max_output_tokens=settings.judge_max_output_tokens,
        )
        return await evaluate_answers(cases, answer, judge)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the answer evals on the golden set.")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    parser.add_argument("--baseline", type=Path, help="an earlier answer report to compare with")
    parser.add_argument("--llm-model", help="OpenRouter model id, instead of LLM_MODEL")
    parser.add_argument("--llm-routing-provider", help="provider slug to pin, empty for none")
    parser.add_argument("--llm-reasoning-effort", choices=get_args(ReasoningEffort))
    parser.add_argument("--answer-prompt", help="prompt version, e.g. answer_v2")
    args = parser.parse_args(argv)
    variant: RetrievalVariant = args.variant  # argparse has checked it against VARIANTS

    settings = llm_settings(
        get_settings(),
        model=args.llm_model,
        routing_provider=args.llm_routing_provider,
        effort=args.llm_reasoning_effort,
        prompt=args.answer_prompt,
    )
    cases = load_golden(args.golden)
    rubric = load_rubric(args.rubric)
    baseline = None
    if args.baseline is not None:  # read before the paid run, so a wrong path fails early
        baseline = AnswerReport.model_validate_json(args.baseline.read_text(encoding="utf-8"))

    with logged_run(
        "answer-evals",
        settings,
        variant=variant,
        golden=args.golden,
        golden_sha256=sha256_of_file(args.golden),
        rubric_version=rubric.version,
    ) as run:
        report, path = run_and_report(settings, variant, cases, rubric, args, run.run_id)
        log_event(
            logger,
            "eval.done",
            report=path,
            overall=report.overall.model_dump(),
            answer_cost_usd=report.answer_cost_usd,
            judge_cost_usd=report.judge_cost_usd,
        )
    changes = changed_questions(baseline, report) if baseline is not None else None
    print(format_summary(report, changes))
    print(f"Report: {path}")
    print(f"Run log: {run.file}")
    return 0


def run_and_report(
    settings: Settings,
    variant: RetrievalVariant,
    cases: list[GoldenCase],
    rubric: Rubric,
    args: argparse.Namespace,
    run_id: str,
) -> tuple[AnswerReport, Path]:
    results = asyncio.run(run_variant(settings, variant, cases, rubric))
    metadata = AnswerReportMetadata(
        variant=variant,
        corpus_version=settings.spring_boot_version,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model if uses_reranker(variant) else None,
        retrieval_top_k=settings.retrieval_top_k,
        answer_model=settings.llm_model,
        answer_prompt_version=settings.answer_prompt_version,
        judge_model=settings.judge_model,
        judge_effort=settings.judge_effort,
        llm_provider=settings.llm_provider,
        judge_provider=settings.judge_provider,
        rubric_version=rubric.version,
        rubric_sha256=sha256_of_file(args.rubric),
        golden_sha256=sha256_of_file(args.golden),
        git_commit=current_commit(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        run_id=run_id,
    )
    report = build_report(metadata, results)
    path = report_path(
        variant,
        args.golden,
        answer_model=settings.llm_model,
        answer_prompt=settings.answer_prompt_version,
    )
    write_report(path, report)
    return report, path


if __name__ == "__main__":
    raise SystemExit(main())
