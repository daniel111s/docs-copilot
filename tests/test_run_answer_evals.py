"""The answer eval runner with a fake service and a fake judge: no database, no paid API."""

import json
import logging
from pathlib import Path

import pytest

from docs_copilot.config import Settings
from docs_copilot.generation.answer import AskResult
from docs_copilot.generation.citations import Citation, InvalidCitationError, ParsedAnswer
from docs_copilot.generation.llm_client import Completion, EmptyCompletionError
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER
from docs_copilot.logging_setup import request_id_var
from docs_copilot.retrieval.vector import RetrievedChunk
from evals.answer_metrics import (
    AnswerReport,
    AnswerReportMetadata,
    AnswerResult,
    Verdict,
    changed_questions,
)
from evals.golden_set import GoldenCase
from evals.judge import Judge, load_rubric
from evals.run_answer_evals import (
    DEFAULT_RUBRIC,
    build_report,
    evaluate_answers,
    format_summary,
    llm_settings,
    report_path,
    write_report,
)

URL = "https://docs.spring.io/spring-boot/3.5/reference/web/servlet.html"
PORT = RetrievedChunk(1, "web/servlet.html", URL, ("Servlet", "Port"), "Set server.port.", 0.6)
OTHER = RetrievedChunk(2, "web/other.html", URL, ("Other", "Misc"), "Unrelated.", 0.5)

PASS = '{"reasoning": "fine", "verdict": "pass"}'
FAIL = '{"reasoning": "server.address is not in the sources", "verdict": "fail"}'


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def case(case_id: str, *, answerable: bool = True, **labels: object) -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": case_id,
            "question": f"Question {case_id}?",
            "expected_answer": "Set server.port.",
            "expected_sources": [{"page": "web/servlet.html", "heading": "Port"}]
            if answerable
            else [],
            "category": "property" if answerable else "not_in_docs",
            "answerable": answerable,
            **labels,
        }
    )


def asked(text: str, chunks: list[RetrievedChunk], *, cited: int = 0) -> AskResult:
    answered = text != NOT_FOUND_ANSWER
    citations = [Citation(number, chunks[number - 1]) for number in range(1, cited + 1)]
    completion = Completion(text, "fake-answer", 900, 50, 0, 0.0003, 20.0, "STOP", "Google")
    return AskResult(f"q {text}", ParsedAnswer(text, citations, answered), chunks, completion, 5.0)


class FakeService:
    """The question-answering service: a prepared AskResult (or error) per question."""

    def __init__(self, answers: dict[str, AskResult | Exception]) -> None:
        self.answers = answers

    async def __call__(self, question: str) -> AskResult:
        answer = self.answers[question]
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeJudgeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.systems: list[str] = []

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        self.systems.append(system)
        reply = self.replies.pop(0)
        return Completion(reply, "fake-judge", 500, 40, 60, 0.0001, 9.0, "STOP", "Anthropic")


def judge(llm: FakeJudgeLLM) -> Judge:
    return Judge(llm, load_rubric(DEFAULT_RUBRIC), Path("prompts"), max_output_tokens=2048)


async def evaluate_one(
    golden: GoldenCase, answer: AskResult | Exception, *replies: str
) -> tuple[AnswerResult, FakeJudgeLLM]:
    llm = FakeJudgeLLM(*replies)
    results = await evaluate_answers([golden], FakeService({golden.question: answer}), judge(llm))
    return results[0], llm


@pytest.mark.anyio
async def test_answered_question_is_judged_for_faithfulness_and_correctness() -> None:
    result, llm = await evaluate_one(
        case("t1"), asked("Set server.port [1].", [PORT], cited=1), PASS, PASS
    )

    assert len(llm.systems) == 2
    assert "faithfulness" in llm.systems[0] and "correctness" in llm.systems[1]
    assert (result.faithfulness_score, result.correctness_score, result.refusal_score) == (
        1.0,
        1.0,
        None,
    )
    assert result.cited == ["web/servlet.html > Port"]
    assert result.context_has_source is True
    assert result.answer_cost_usd == pytest.approx(0.0003)
    assert result.judge_cost_usd == pytest.approx(0.0002)
    # Who ran each model, so a report shows that the pinned providers were used.
    assert result.answer_provider == "Google"
    assert result.faithfulness is not None and result.faithfulness.provider == "Anthropic"


@pytest.mark.anyio
async def test_context_without_an_expected_source_is_recorded() -> None:
    result, _ = await evaluate_one(
        case("t1"), asked("Unrelated [1].", [OTHER], cited=1), PASS, FAIL
    )

    assert result.context_has_source is False  # a wrong answer caused by retrieval, not the LLM
    assert result.correctness_score == 0.0


@pytest.mark.anyio
async def test_refusing_an_answerable_question_fails_correctness_without_a_judge_call() -> None:
    result, llm = await evaluate_one(case("t1"), asked(NOT_FOUND_ANSWER, [PORT]))

    assert llm.systems == []
    assert result.correctness_score == 0.0
    assert result.faithfulness_score is None  # saying "not found" claims nothing


@pytest.mark.anyio
async def test_refusing_a_question_the_docs_do_not_answer_passes_without_a_judge_call() -> None:
    result, llm = await evaluate_one(case("n1", answerable=False), asked(NOT_FOUND_ANSWER, [OTHER]))

    assert llm.systems == []
    assert (result.refusal_score, result.correctness_score, result.faithfulness_score) == (
        1.0,
        None,
        None,
    )
    assert result.context_has_source is None


@pytest.mark.anyio
async def test_answering_a_question_the_docs_do_not_answer_fails_refusal() -> None:
    result, llm = await evaluate_one(
        case("n1", answerable=False), asked("Use spring.magic [1].", [OTHER], cited=1), FAIL
    )

    assert len(llm.systems) == 1  # faithfulness only: there is no reference to be correct to
    assert (result.refusal_score, result.faithfulness_score) == (0.0, 0.0)


@pytest.mark.anyio
async def test_citing_a_source_that_was_not_given_fails_without_a_judge_call() -> None:
    error = InvalidCitationError("answer cites [7], but only 5 sources exist")

    result, llm = await evaluate_one(case("t1"), error)

    assert llm.systems == []
    assert result.error == "answer cites [7], but only 5 sources exist"
    assert (result.faithfulness_score, result.correctness_score) == (0.0, 0.0)


@pytest.mark.anyio
async def test_judge_error_is_left_out_of_the_score_and_counted() -> None:
    cases = [case("t1"), case("t2")]
    service = FakeService(
        {
            "Question t1?": asked("Set server.port [1].", [PORT], cited=1),
            "Question t2?": asked("Set server.port [1].", [PORT], cited=1),
        }
    )
    llm = FakeJudgeLLM(PASS, "no idea", PASS, FAIL)

    results = await evaluate_answers(cases, service, judge(llm))
    report = build_report(metadata(), results)

    # t1's correctness reply cannot be read, so only t2 (a fail) is scored, not 0 out of 2.
    assert report.overall.correctness == 0.0
    assert report.overall.correctness_questions == 1
    assert report.overall.faithfulness == 1.0
    assert report.overall.judge_errors == 1


def result(case_id: str, **values: object) -> AnswerResult:
    fields: dict[str, object] = {
        "id": case_id,
        "category": "property",
        "question": f"Question {case_id}?",
        "answerable": True,
        "answer": "Set server.port [1].",
        "answered": True,
        "cited": [],
        "context_has_source": True,
        "faithfulness": Verdict(passed=True, reasoning="ok", cost_usd=0.0001),
        "correctness": Verdict(passed=True, reasoning="ok", cost_usd=0.0001),
        "answer_cost_usd": 0.0003,
    }
    return AnswerResult.model_validate(fields | values)


def metadata(variant: str = "vector") -> AnswerReportMetadata:
    return AnswerReportMetadata(
        variant=variant,
        corpus_version="v3.5.16",
        embedding_model="voyage-4-lite",
        reranker_model=None,
        retrieval_top_k=5,
        answer_model="gemini-3.5-flash-lite",
        answer_prompt_version="answer_v1",
        judge_model="claude-haiku-5-5",
        judge_effort="low",
        llm_provider="openrouter",
        judge_provider="openrouter",
        rubric_version="answer_v1",
        rubric_sha256="abc",
        golden_sha256="def",
        git_commit="0" * 40,
        created_at="2026-12-04T12:00:00+00:00",
    )


def failed() -> Verdict:
    return Verdict(passed=False, reasoning="server.address is missing", cost_usd=0.0001)


def test_report_scores_overall_per_label_and_sums_the_cost() -> None:
    results = [
        result("t1", style="task"),
        result("t2", style="vague", correctness=failed()),
        result(
            "n1",
            category="not_in_docs",
            answerable=False,
            answer=NOT_FOUND_ANSWER,
            answered=False,
            context_has_source=None,
            faithfulness=None,
            correctness=None,
            style="near_miss",
        ),
    ]

    report = build_report(metadata(), results)

    assert report.overall.questions == 3
    assert report.overall.correctness == pytest.approx(0.5)
    assert report.overall.refusal == 1.0
    assert report.overall.answered_correctness == pytest.approx(0.5)
    assert report.by_style["vague"].correctness == 0.0
    assert report.by_category["not_in_docs"].correctness is None  # nothing to score
    assert report.answer_cost_usd == pytest.approx(0.0009)
    assert report.judge_cost_usd == pytest.approx(0.0004)


def test_questions_that_got_worse_or_better_are_listed() -> None:
    baseline = build_report(metadata("vector"), [result("t1"), result("t2", correctness=failed())])
    current = build_report(
        metadata("vector_rerank"), [result("t1", correctness=failed()), result("t2")]
    )

    changes = changed_questions(baseline, current)

    assert [(c.id, c.metric, c.before, c.after, c.worse) for c in changes] == [
        ("t1", "correctness", 1.0, 0.0, True),
        ("t2", "correctness", 0.0, 1.0, False),
    ]
    summary = format_summary(current, changes)
    assert "Worse than the baseline (1):" in summary
    assert "t1 correctness" in summary


def test_report_is_written_and_read_back(tmp_path: Path) -> None:
    report = build_report(metadata(), [result("t1", correctness=failed())])
    path = tmp_path / "reports" / "answers.json"

    write_report(path, report)

    saved = json.loads(path.read_text())
    assert saved["questions"][0]["correctness_score"] == 0.0
    assert AnswerReport.model_validate_json(path.read_text()).questions[0].id == "t1"


def test_report_file_is_named_after_variant_and_golden_set() -> None:
    assert report_path("vector_rerank", Path("evals/golden/golden_v2.jsonl")) == Path(
        "evals/reports/answers_vector_rerank_golden_v2.json"
    )


def test_summary_shows_the_failed_questions_with_the_judges_reason() -> None:
    report = build_report(metadata(), [result("t2", correctness=failed())])

    summary = format_summary(report, None)

    assert "correctness 0.000" in summary
    assert "Ran on: answers direct x1, judge direct x2" in summary
    assert "t2 correctness: server.address is missing" in summary


def test_correctness_on_answered_questions_leaves_refusals_out() -> None:
    results = [
        result("t1"),
        result("t2", answer=NOT_FOUND_ANSWER, answered=False, faithfulness=None, correctness=None),
    ]

    scores = build_report(metadata(), results).overall

    assert (scores.correctness, scores.correctness_questions) == (0.5, 2)
    assert (scores.answered_correctness, scores.answered_correctness_questions) == (1.0, 1)
    assert scores.refused_answerable == 1


def test_a_report_from_before_answered_correctness_can_be_a_baseline() -> None:
    saved = build_report(metadata(), [result("t1")]).model_dump(mode="json")
    for name in ("answered_correctness", "answered_correctness_questions", "refused_answerable"):
        del saved["overall"][name]  # judge v1 reports were written without these fields

    report = AnswerReport.model_validate(saved)

    assert report.overall.answered_correctness is None
    assert report.questions[0].id == "t1"


@pytest.mark.anyio
async def test_each_case_logs_its_scores_under_its_own_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        await evaluate_one(case("t1"), asked("Set server.port [1].", [PORT], cited=1), PASS, FAIL)

    [event] = [r for r in caplog.records if getattr(r, "event", None) == "eval.case"]
    assert event.fields == {  # type: ignore[attr-defined]
        "case_id": "t1",
        "answered": True,
        "context_has_source": True,
        "faithfulness_score": 1.0,
        "correctness_score": 0.0,
        "refusal_score": None,
        "judge_errors": 0,
        "answer_cost_usd": 0.0003,
        "judge_cost_usd": 0.0002,
    }
    assert request_id_var.get() is None  # the case's id is reset after it


@pytest.mark.anyio
async def test_each_answer_records_how_long_the_service_took() -> None:
    result, _ = await evaluate_one(case("t1"), asked(NOT_FOUND_ANSWER, [PORT]))

    assert result.answer_latency_ms is not None and result.answer_latency_ms >= 0


def test_report_gives_latency_percentiles_by_nearest_rank() -> None:
    results = [result(f"t{n}", answer_latency_ms=ms) for n, ms in enumerate([300, 100, 400, 200])]

    report = build_report(metadata(), results)

    assert (report.latency_p50_ms, report.latency_p95_ms) == (200, 400)


def test_a_report_of_another_answer_model_does_not_replace_the_baseline() -> None:
    golden = Path("evals/golden/golden_v2.jsonl")

    assert report_path("vector", golden) == Path("evals/reports/answers_vector_golden_v2.json")
    assert report_path("vector", golden, answer_model="deepseek/deepseek-v4-flash") == Path(
        "evals/reports/answers_vector_golden_v2_deepseek_deepseek-v4-flash.json"
    )


def test_answer_model_flags_override_only_what_is_given() -> None:
    base = Settings(_env_file=None, database_url="postgresql://x/y")  # type: ignore[call-arg]

    changed = llm_settings(
        base, model="z-ai/glm-5.3-flash", routing_provider="z-ai/fp8", effort=None
    )

    assert (changed.llm_model, changed.llm_routing_provider) == ("z-ai/glm-5.3-flash", "z-ai/fp8")
    assert changed.llm_reasoning_effort == base.llm_reasoning_effort
    assert llm_settings(base, model=None, routing_provider=None, effort=None) == base


def test_a_report_of_another_answer_prompt_does_not_replace_the_baseline() -> None:
    golden = Path("evals/golden/golden_v2.jsonl")

    # Demo branch: the broken prompt is the default here, so it writes the baseline report name.
    assert report_path("vector", golden, answer_prompt="answer_broken_demo") == Path(
        "evals/reports/answers_vector_golden_v2.json"
    )
    assert report_path("vector", golden, answer_prompt="answer_v2") == Path(
        "evals/reports/answers_vector_golden_v2_answer_v2.json"
    )


def test_the_answer_prompt_flag_overrides_the_prompt_version() -> None:
    base = Settings(_env_file=None, database_url="postgresql://x/y")  # type: ignore[call-arg]

    changed = llm_settings(base, model=None, routing_provider=None, effort=None, prompt="answer_v2")

    assert changed.answer_prompt_version == "answer_v2"


@pytest.mark.anyio
async def test_an_empty_answer_fails_an_answerable_question_without_stopping_the_run() -> None:
    error = EmptyCompletionError("OpenRouter returned no text (finish_reason=length)")

    result, llm = await evaluate_one(case("t1"), error)

    assert llm.systems == []  # nothing to judge
    assert result.empty_answer is True
    assert result.error == "OpenRouter returned no text (finish_reason=length)"
    assert (result.correctness_score, result.faithfulness_score) == (0.0, None)


@pytest.mark.anyio
async def test_an_empty_answer_is_not_a_refusal() -> None:
    error = EmptyCompletionError("no text")

    result, _ = await evaluate_one(case("n1", answerable=False), error)

    assert result.refusal_score == 0.0  # the user got an error, not "not found"


def test_report_counts_empty_answers_apart_from_refusals() -> None:
    results = [
        result("t1"),
        result(
            "t2",
            answer="",
            answered=False,
            faithfulness=None,
            correctness=None,
            empty_answer=True,
            error="no text",
        ),
        result("t3", answer=NOT_FOUND_ANSWER, answered=False, faithfulness=None, correctness=None),
    ]

    scores = build_report(metadata(), results).overall

    assert scores.empty_answers == 1
    assert scores.refused_answerable == 1  # t3 only
    assert scores.correctness == pytest.approx(1 / 3)

    summary = format_summary(build_report(metadata(), results), None)
    assert "empty answers 1" in summary
    assert "t2 empty answer: no text" in summary
