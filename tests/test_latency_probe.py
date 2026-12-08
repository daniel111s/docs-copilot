"""The latency probe against a mocked service: no network, no paid API."""

import httpx
import pytest
import respx

from evals.golden_set import GoldenCase
from evals.latency_probe import (
    ProbeResult,
    build_summary,
    format_summary,
    probe_case,
    probe_cases,
)

BASE_URL = "https://docs-copilot.example.run.app"


def case(case_id: str = "G01", question: str = "How do I change the server port?") -> GoldenCase:
    return GoldenCase(
        id=case_id,
        question=question,
        expected_answer="Set server.port.",
        expected_sources=[{"page": "web/servlet.html", "heading": "Port"}],
        category="property",
        answerable=True,
    )


def ask_body(*, cost: float | None = 0.002, answered: bool = True) -> dict[str, object]:
    llm = None
    if cost is not None:
        llm = {
            "model": "google/gemini-3.5-flash-lite",
            "input_tokens": 2900,
            "output_tokens": 500,
            "thinking_tokens": 0,
            "cost_usd": cost,
            "latency_ms": 1800.0,
        }
    return {
        "answer": "Set server.port [1].",
        "answered": answered,
        "citations": [],
        "retrieval_ms": 250.0,
        "llm": llm,
    }


def result(case_id: str, latency_ms: float, *, cost: float | None = 0.002) -> ProbeResult:
    return ProbeResult(
        id=case_id,
        status=200,
        latency_ms=latency_ms,
        retrieval_ms=200.0,
        llm_ms=1500.0,
        cost_usd=cost,
        answered=True,
        error=None,
    )


@respx.mock
def test_probe_case_sends_the_question_and_reads_the_server_timings() -> None:
    route = respx.post(f"{BASE_URL}/ask").mock(return_value=httpx.Response(200, json=ask_body()))

    with httpx.Client() as client:
        probed = probe_case(client, BASE_URL, case())

    assert route.calls.last.request.read() == b'{"question":"How do I change the server port?"}'
    assert probed.status == 200
    assert probed.latency_ms > 0
    assert probed.retrieval_ms == 250.0
    assert probed.llm_ms == 1800.0
    assert probed.cost_usd == 0.002
    assert probed.answered is True
    assert probed.error is None


@respx.mock
def test_a_refused_question_has_no_llm_cost_when_nothing_was_retrieved() -> None:
    respx.post(f"{BASE_URL}/ask").mock(
        return_value=httpx.Response(200, json=ask_body(cost=None, answered=False))
    )

    with httpx.Client() as client:
        probed = probe_case(client, BASE_URL, case())

    assert probed.cost_usd is None
    assert probed.llm_ms is None
    assert probed.answered is False


@respx.mock
def test_an_error_status_is_recorded_not_raised() -> None:
    respx.post(f"{BASE_URL}/ask").mock(return_value=httpx.Response(503, text="unavailable"))

    with httpx.Client() as client:
        probed = probe_case(client, BASE_URL, case())

    assert probed.status == 503
    assert probed.error == "HTTP 503"
    assert probed.cost_usd is None


@respx.mock
def test_a_timeout_is_recorded_not_raised() -> None:
    respx.post(f"{BASE_URL}/ask").mock(side_effect=httpx.ReadTimeout("slow"))

    with httpx.Client() as client:
        probed = probe_case(client, BASE_URL, case())

    assert probed.status is None
    assert probed.error == "ReadTimeout"


@respx.mock
def test_a_trailing_slash_in_the_url_is_ignored() -> None:
    route = respx.post(f"{BASE_URL}/ask").mock(return_value=httpx.Response(200, json=ask_body()))

    with httpx.Client() as client:
        probe_cases(client, BASE_URL + "/", [case("G01"), case("G02")])

    assert route.call_count == 2


def test_the_first_request_is_kept_apart_from_the_percentiles() -> None:
    # The first request may be a cold start; the warm percentiles leave it out.
    results = [result("G01", 9000.0)] + [result(f"G{n:02}", float(n * 100)) for n in range(2, 22)]

    summary = build_summary(results)

    assert summary.first_request_ms == 9000.0
    assert summary.warm_requests == 20
    assert summary.p50_ms == 1100.0  # nearest rank: the 10th of 200..2100
    assert summary.p95_ms == 2000.0  # the 19th
    assert summary.errors == 0


def test_cost_is_averaged_over_the_questions_that_called_the_model() -> None:
    results = [result("G01", 1000.0, cost=0.002), result("G02", 1000.0, cost=0.004)]
    results.append(result("G03", 1000.0, cost=None))

    summary = build_summary(results)

    assert summary.total_cost_usd == pytest.approx(0.006)
    assert summary.mean_cost_usd == pytest.approx(0.003)


def test_failed_requests_are_counted_and_left_out_of_the_percentiles() -> None:
    failed = ProbeResult(
        id="G02",
        status=503,
        latency_ms=50.0,
        retrieval_ms=None,
        llm_ms=None,
        cost_usd=None,
        answered=None,
        error="HTTP 503",
    )
    results = [result("G01", 3000.0), failed, result("G03", 1000.0)]

    summary = build_summary(results)

    assert summary.errors == 1
    assert summary.warm_requests == 1
    assert summary.p50_ms == 1000.0


def test_format_summary_names_the_cold_start_and_the_percentiles() -> None:
    summary = build_summary([result("G01", 9000.0), result("G02", 1200.0)])

    text = format_summary(summary)

    assert "first request: 9000 ms" in text
    assert "p50 1200 ms" in text
    assert "p95 1200 ms" in text
