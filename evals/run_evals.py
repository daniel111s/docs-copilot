"""Retrieval evals on the golden set: uv run python -m evals.run_evals --variant vector

For every answerable golden case it retrieves RETRIEVE_K chunks, finds the rank of the first
expected source, and writes evals/reports/retrieval_<variant>.json with scores overall, per
category and per question. Calls the embedding API once per question (paid, ask first).

Only the vector variant exists so far; hybrid and hybrid_rerank come with their retrieval.
"""

import argparse
import asyncio
import hashlib
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx
import psycopg

from docs_copilot.config import get_settings
from docs_copilot.embeddings import create_query_embedder
from docs_copilot.generation.answer import Retriever
from docs_copilot.retrieval.vector import RetrievedChunk, retrieve_by_vector
from evals.golden_set import GoldenCase, load_golden
from evals.retrieval_metrics import (
    RECALL_K,
    RETRIEVE_K,
    QuestionResult,
    ReportMetadata,
    RetrievalReport,
    first_relevant_rank,
    scores_of,
)

DEFAULT_GOLDEN = Path("evals/golden/golden.jsonl")
REPORTS_DIR = Path("evals/reports")
VARIANTS = ("vector", "hybrid", "hybrid_rerank")
IMPLEMENTED_VARIANTS = ("vector",)
HTTP_TIMEOUT_SECONDS = 30.0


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
        chunks = await retrieve(case.question)
        results.append(
            QuestionResult(
                id=case.id,
                category=case.category,
                question=case.question,
                rank=first_relevant_rank(case, chunks),
                retrieved=[label_of(chunk) for chunk in chunks],
            )
        )
    return results


def label_of(chunk: RetrievedChunk) -> str:
    """Page and headings below the page title, e.g. "web/servlet.html > CORS Support"."""
    return " > ".join((chunk.source_path, *chunk.heading_path[1:]))


def build_report(metadata: ReportMetadata, results: list[QuestionResult]) -> RetrievalReport:
    by_category: dict[str, list[QuestionResult]] = defaultdict(list)
    for result in results:
        by_category[result.category.value].append(result)
    return RetrievalReport(
        metadata=metadata,
        overall=scores_of(results),
        by_category={category: scores_of(group) for category, group in sorted(by_category.items())},
        questions=results,
    )


def write_report(path: Path, report: RetrievalReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def format_summary(report: RetrievalReport) -> str:
    lines = [
        f"Variant {report.metadata.variant}: {report.overall.questions} questions, "
        f"recall@{RECALL_K} {report.overall.recall_at_5:.3f}, MRR {report.overall.mrr:.3f}",
        "By category:",
    ]
    for category, scores in report.by_category.items():
        lines.append(
            f"  {category:<12} {scores.questions:>3} questions  "
            f"recall@{RECALL_K} {scores.recall_at_5:.3f}  MRR {scores.mrr:.3f}"
        )
    missed = [result for result in report.questions if result.recall_at_5 == 0.0]
    lines.append(f"Missed in the top {RECALL_K} ({len(missed)}):")
    for result in missed:
        where = f"rank {result.rank}" if result.rank is not None else f"not in top {RETRIEVE_K}"
        lines.append(f"  {result.id} ({where}) {result.question}")
    return "\n".join(lines)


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


async def run_vector(cases: list[GoldenCase]) -> list[QuestionResult]:
    settings = get_settings()
    async with (
        httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as http,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        retrieve = partial(
            retrieve_by_vector,
            connection,
            create_query_embedder(settings, http),
            corpus_version=settings.spring_boot_version,
            k=RETRIEVE_K,
        )
        return await evaluate_retrieval(cases, retrieve)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the retrieval evals on the golden set.")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    args = parser.parse_args(argv)
    if args.variant not in IMPLEMENTED_VARIANTS:
        print(f"Variant {args.variant} is not implemented yet.")
        return 1

    settings = get_settings()
    cases = load_golden(args.golden)
    results = asyncio.run(run_vector(cases))
    metadata = ReportMetadata(
        variant=args.variant,
        corpus_version=settings.spring_boot_version,
        embedding_model=settings.embedding_model,
        golden_sha256=sha256_of_file(args.golden),
        git_commit=current_commit(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        retrieve_k=RETRIEVE_K,
    )
    report = build_report(metadata, results)
    path = REPORTS_DIR / f"retrieval_{args.variant}.json"
    write_report(path, report)
    print(format_summary(report))
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
