"""Retrieval evals on the golden set: uv run python -m evals.run_evals --variant vector

For every answerable golden case it retrieves RETRIEVE_K chunks, finds the rank of the first
expected source, and writes a report to evals/reports/ (see report_path) with scores overall,
per category, per v2 label (style, messy, author) and per question. Calls the embedding API
once per question (paid, ask first). Choose the golden file with --golden.

The variants are those of docs_copilot.retrieval.variants. The *_rerank variants also call
the Voyage rerank API once per question.
"""

import argparse
import asyncio
import hashlib
import logging
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import get_args

import httpx
import psycopg

from docs_copilot.config import RetrievalVariant, get_settings
from docs_copilot.embeddings import create_query_embedder
from docs_copilot.generation.answer import Retriever
from docs_copilot.logging_setup import log_event, request_context
from docs_copilot.retrieval.rerank import create_reranker
from docs_copilot.retrieval.variants import retrieve_with_variant, uses_reranker
from docs_copilot.retrieval.vector import RetrievedChunk
from docs_copilot.run_context import logged_run
from evals.golden_set import GoldenCase, load_golden
from evals.retrieval_metrics import (
    MRR_K,
    RECALL_K,
    RETRIEVE_K,
    QuestionResult,
    ReportMetadata,
    RetrievalReport,
    Scores,
    first_relevant_rank,
    scores_of,
)

DEFAULT_GOLDEN = Path("evals/golden/golden.jsonl")
REPORTS_DIR = Path("evals/reports")
VARIANTS: tuple[RetrievalVariant, ...] = get_args(RetrievalVariant)
HTTP_TIMEOUT_SECONDS = 30.0
KEPT_LABELS = 10  # retrieved chunks listed per question in the report; the rank uses all

logger = logging.getLogger(__name__)


async def evaluate_retrieval(
    cases: Sequence[GoldenCase], retrieve: Retriever
) -> list[QuestionResult]:
    """Retrieve for every answerable case, one at a time, in golden order.

    Questions the docs do not answer have no expected source, so they have no rank; they are
    scored later by the answer evals (does the service say it does not know).
    """
    results = []
    for case in cases:
        if not case.answerable:
            continue
        with request_context(case.id):  # tags the embedding and rerank calls of this case
            chunks = await retrieve(case.question)
            rank = first_relevant_rank(case, chunks)
            log_event(logger, "eval.case", case_id=case.id, rank=rank)
        results.append(
            QuestionResult(
                id=case.id,
                category=case.category,
                question=case.question,
                rank=rank,
                retrieved=[label_of(chunk) for chunk in chunks[:KEPT_LABELS]],
                style=case.style,
                messy=case.messy,
                author=case.author,
            )
        )
    return results


def label_of(chunk: RetrievedChunk) -> str:
    """Page and headings below the page title, e.g. "web/servlet.html > CORS Support"."""
    return " > ".join((chunk.source_path, *chunk.heading_path[1:]))


def build_report(metadata: ReportMetadata, results: list[QuestionResult]) -> RetrievalReport:
    return RetrievalReport(
        metadata=metadata,
        overall=scores_of(results),
        by_category=scores_by(results, lambda result: result.category.value),
        by_style=scores_by(results, lambda result: result.style),
        by_messy=scores_by(results, messy_label),
        by_author=scores_by(results, lambda result: result.author),
        questions=results,
    )


def scores_by(
    results: list[QuestionResult], label: Callable[[QuestionResult], str | None]
) -> dict[str, Scores]:
    """Scores per group of questions with the same label. Questions with no label are left out."""
    groups: dict[str, list[QuestionResult]] = defaultdict(list)
    for result in results:
        key = label(result)
        if key is not None:
            groups[key].append(result)
    return {key: scores_of(group) for key, group in sorted(groups.items())}


def messy_label(result: QuestionResult) -> str | None:
    if result.messy is None:
        return None
    return "messy" if result.messy else "clean"


def report_path(variant: str, golden: Path) -> Path:
    """retrieval_<variant>.json for the v1 golden set, retrieval_<variant>_<file>.json for others.

    v1 keeps the name it had before v2 existed, so its report can be compared with main.
    """
    if golden.name == DEFAULT_GOLDEN.name:
        return REPORTS_DIR / f"retrieval_{variant}.json"
    return REPORTS_DIR / f"retrieval_{variant}_{golden.stem}.json"


def write_report(path: Path, report: RetrievalReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def format_summary(report: RetrievalReport) -> str:
    overall = report.overall
    lines = [
        f"Variant {report.metadata.variant}: {overall.questions} questions, "
        f"recall@{RECALL_K} {overall.recall_at_5:.3f}, MRR@{MRR_K} {overall.mrr:.3f}, "
        f"recall@20 {overall.recall_at_20:.3f}, recall@50 {overall.recall_at_50:.3f}",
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
            lines.extend(format_scores(label, scores) for label, scores in scores_per_label.items())
    missed = [result for result in report.questions if result.recall_at_5 == 0.0]
    lines.append(f"Missed in the top {RECALL_K} ({len(missed)}):")
    for result in missed:
        where = f"rank {result.rank}" if result.rank is not None else f"not in top {RETRIEVE_K}"
        lines.append(f"  {result.id} ({where}) {result.question}")
    unreachable = [result for result in report.questions if result.rank is None]
    lines.append(f"Not in the top {RETRIEVE_K}, out of a reranker's reach ({len(unreachable)}):")
    lines.extend(f"  {result.id} {result.question}" for result in unreachable)
    return "\n".join(lines)


def format_scores(label: str, scores: Scores) -> str:
    return (
        f"  {label:<14} {scores.questions:>3} questions  "
        f"recall@{RECALL_K} {scores.recall_at_5:.3f}  MRR@{MRR_K} {scores.mrr:.3f}  "
        f"recall@20 {scores.recall_at_20:.3f}  recall@50 {scores.recall_at_50:.3f}"
    )


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_commit() -> str:
    """The checked-out commit, with "-dirty" when tracked files have uncommitted changes.

    Reports are left out: an earlier report does not change the result of this run.
    """
    commit = run_git("rev-parse", "HEAD")
    changes = run_git(
        "status", "--porcelain", "--untracked-files=no", "--", ".", f":!{REPORTS_DIR}"
    )
    return commit + "-dirty" if changes else commit


def run_git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


async def run_variant(variant: RetrievalVariant, cases: list[GoldenCase]) -> list[QuestionResult]:
    settings = get_settings()
    async with (
        httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as http,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        retrieve = partial(
            retrieve_with_variant,
            variant,
            connection,
            create_query_embedder(settings, http),
            create_reranker(settings, http),
            corpus_version=settings.spring_boot_version,
            k=RETRIEVE_K,
        )
        return await evaluate_retrieval(cases, retrieve)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the retrieval evals on the golden set.")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    args = parser.parse_args(argv)
    variant: RetrievalVariant = args.variant  # argparse has checked it against VARIANTS

    settings = get_settings()
    cases = load_golden(args.golden)
    with logged_run(
        "retrieval-evals",
        settings,
        variant=variant,
        golden=args.golden,
        golden_sha256=sha256_of_file(args.golden),
    ) as run:
        results = asyncio.run(run_variant(variant, cases))
        report = build_report(report_metadata(variant, args.golden, run.run_id), results)
        path = report_path(variant, args.golden)
        write_report(path, report)
        log_event(logger, "eval.done", report=path, overall=report.overall.model_dump())
    print(format_summary(report))
    print(f"Report: {path}")
    print(f"Run log: {run.file}")
    return 0


def report_metadata(variant: RetrievalVariant, golden: Path, run_id: str) -> ReportMetadata:
    settings = get_settings()
    return ReportMetadata(
        variant=variant,
        corpus_version=settings.spring_boot_version,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model if uses_reranker(variant) else None,
        golden_sha256=sha256_of_file(golden),
        git_commit=current_commit(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        retrieve_k=RETRIEVE_K,
        run_id=run_id,
    )


if __name__ == "__main__":
    raise SystemExit(main())
