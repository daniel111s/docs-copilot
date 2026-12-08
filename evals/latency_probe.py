"""Latency and cost of the deployed service, as a user sees them:
uv run python -m evals.latency_probe --url https://<service>.run.app [--golden ...] [--limit N]

Paid: every question goes through the real service, which calls Voyage (query embedding) and the
answer model, about $0.002 per question. Always ask before running it.

The questions of a golden set are sent to POST /ask one after another, never in parallel: this
measures how long one question takes, not how many the service can take at once. The time is
taken on the client, from sending the request to reading the whole response, so it includes the
network and Cloud Run's front end, which the server's own retrieval_ms and llm.latency_ms leave
out.

The first request is reported on its own. Cloud Run scales to zero after some idle minutes, so
when the service was idle the first request also pays for starting the container and opening
the database connections (a cold start). p50 and p95 are over the requests after it. To measure a
cold start, run the probe after the service has had no traffic for at least 15 minutes.
"""

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError

from docs_copilot.api.models import AskResponse
from docs_copilot.config import get_settings
from docs_copilot.logging_setup import log_event
from docs_copilot.run_context import git_state, logged_run, sha256_of
from evals.answer_metrics import percentile
from evals.golden_set import GoldenCase, load_golden
from evals.run_answer_evals import DEFAULT_GOLDEN
from evals.run_evals import REPORTS_DIR

logger = logging.getLogger(__name__)

# Above the service's own 60 s request timeout, so a slow answer shows up as the service's
# error rather than as the probe giving up first.
REQUEST_TIMEOUT_SECONDS = 70.0


class ProbeResult(BaseModel):
    id: str
    status: int | None  # None when no response came back (timeout, connection error)
    latency_ms: float  # on the client: request sent to response read
    retrieval_ms: float | None  # as the server reports it
    llm_ms: float | None  # None when the model was not called
    cost_usd: float | None  # answer model, at list price
    answered: bool | None
    error: str | None


class LatencySummary(BaseModel):
    requests: int
    errors: int
    first_request_ms: float | None  # a cold start when the service was idle before the run
    warm_requests: int  # successful requests after the first one
    p50_ms: float | None
    p95_ms: float | None
    mean_cost_usd: float | None  # over the questions that called the model
    total_cost_usd: float


class LatencyMetadata(BaseModel):
    url: str
    golden: str
    golden_sha256: str | None
    git_commit: str | None
    created_at: str


class LatencyReport(BaseModel):
    metadata: LatencyMetadata
    summary: LatencySummary
    questions: list[ProbeResult]


def probe_case(client: httpx.Client, base_url: str, case: GoldenCase) -> ProbeResult:
    """Ask one question and time it. Errors are recorded in the result, never raised, so one
    failed request does not lose the measurements of the others."""
    started = time.perf_counter()
    try:
        response = client.post(f"{base_url}/ask", json={"question": case.question})
    except httpx.HTTPError as error:
        return failed(case, started, status=None, error=type(error).__name__)
    status = response.status_code
    if status != 200:
        return failed(case, started, status=status, error=f"HTTP {status}")
    latency_ms = elapsed_ms(started)
    try:
        body = AskResponse.model_validate_json(response.content)
    except ValidationError:
        return failed(case, started, status=200, error="invalid response body")
    return ProbeResult(
        id=case.id,
        status=200,
        latency_ms=latency_ms,
        retrieval_ms=body.retrieval_ms,
        llm_ms=None if body.llm is None else body.llm.latency_ms,
        cost_usd=None if body.llm is None else body.llm.cost_usd,
        answered=body.answered,
        error=None,
    )


def failed(case: GoldenCase, started: float, *, status: int | None, error: str) -> ProbeResult:
    return ProbeResult(
        id=case.id,
        status=status,
        latency_ms=elapsed_ms(started),
        retrieval_ms=None,
        llm_ms=None,
        cost_usd=None,
        answered=None,
        error=error,
    )


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def probe_cases(
    client: httpx.Client, base_url: str, cases: Sequence[GoldenCase]
) -> list[ProbeResult]:
    """Every question in order, one at a time."""
    base_url = base_url.rstrip("/")
    results: list[ProbeResult] = []
    for case in cases:
        probed = probe_case(client, base_url, case)
        log_event(
            logger,
            "latency.case",
            case_id=probed.id,
            status=probed.status,
            latency_ms=probed.latency_ms,
            error=probed.error,
        )
        results.append(probed)
    return results


def build_summary(results: Sequence[ProbeResult]) -> LatencySummary:
    first = results[0] if results else None
    warm = [r.latency_ms for r in results[1:] if r.error is None]
    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    return LatencySummary(
        requests=len(results),
        errors=sum(1 for r in results if r.error is not None),
        first_request_ms=None if first is None or first.error is not None else first.latency_ms,
        warm_requests=len(warm),
        p50_ms=percentile(warm, 0.5),
        p95_ms=percentile(warm, 0.95),
        mean_cost_usd=sum(costs) / len(costs) if costs else None,
        total_cost_usd=sum(costs),
    )


def format_summary(summary: LatencySummary) -> str:
    cost = "-" if summary.mean_cost_usd is None else f"${summary.mean_cost_usd:.4f}"
    return "\n".join(
        [
            f"requests: {summary.requests}, errors: {summary.errors}",
            f"first request: {milliseconds(summary.first_request_ms)} ms "
            "(a cold start only if the service was idle before the run)",
            f"after it ({summary.warm_requests} requests): p50 {milliseconds(summary.p50_ms)} ms, "
            f"p95 {milliseconds(summary.p95_ms)} ms",
            f"answer model cost: {cost} per question, ${summary.total_cost_usd:.4f} in total",
        ]
    )


def milliseconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def report_path(golden: Path) -> Path:
    return REPORTS_DIR / f"latency_{golden.stem}.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the deployed service's latency.")
    parser.add_argument("--url", required=True, help="the service's base URL, without /ask")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args(argv)

    cases = load_golden(args.golden)[: args.limit]
    settings = get_settings()
    with logged_run("latency-probe", settings, url=args.url, golden=str(args.golden)):
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            results = probe_cases(client, args.url, cases)
        commit = git_state()["git_commit"]
        report = LatencyReport(
            metadata=LatencyMetadata(
                url=args.url.rstrip("/"),
                golden=str(args.golden),
                golden_sha256=sha256_of(args.golden),
                git_commit=commit if isinstance(commit, str) else None,
                created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            ),
            summary=build_summary(results),
            questions=results,
        )
        path = report_path(args.golden)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(format_summary(report.summary))
        print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
