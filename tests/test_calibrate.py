"""Calibration with a fake judge: agreement per metric, judge errors and repeat consistency."""

from pathlib import Path

import pytest

from docs_copilot.config import Settings
from docs_copilot.generation.llm_client import Completion, EmptyCompletionError
from evals.answer_metrics import Verdict
from evals.calibrate import (
    PacedClient,
    agreement_of,
    build_calibration_report,
    consistency_of,
    format_calibration_summary,
    grade_all,
    judge_settings,
    report_path,
)
from evals.calibration_set import MODEL_LABELS_FILE, CalibrationCase, HumanLabel, Source
from evals.judge import Judge, load_rubric
from evals.run_answer_evals import DEFAULT_RUBRIC

PASS = '{"reasoning": "ok", "verdict": "pass"}'
FAIL = '{"reasoning": "server.address is missing", "verdict": "fail"}'


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def case(case_id: str) -> CalibrationCase:
    source = Source(
        number=1,
        chunk_id=1,
        source_path="web/servlet.html",
        source_url="https://docs.spring.io/x",
        heading_path=("Servlet", "Port"),
        content="Set server.port.",
    )
    return CalibrationCase(
        id=case_id,
        case_id="G01",
        variant="vector",
        run_id="r1",
        category="property",
        question="How do I change the port?",
        reference_answer="Set server.port.",
        answer="Set server.port [1].",
        cited=[1],
        sources=[source],
    )


def label(case_id: str, faithfulness: str = "pass", correctness: str = "pass") -> HumanLabel:
    return HumanLabel.model_validate(
        {
            "id": case_id,
            "faithfulness": faithfulness,
            "correctness": correctness,
            "note": "",
            "labelled_at": "t",
        }
    )


class FakeJudgeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        return Completion(reply, "fake-judge", 500, 40, 60, 0.0001, 9.0, "STOP", "Anthropic")


def judge(llm: FakeJudgeLLM) -> Judge:
    return Judge(llm, load_rubric(DEFAULT_RUBRIC), Path("prompts"), max_output_tokens=2048)


def verdict(passed: bool | None) -> Verdict:
    return Verdict(passed=passed, reasoning="r", cost_usd=0.0)


@pytest.mark.anyio
async def test_each_answer_is_graded_on_both_metrics_once_per_repeat() -> None:
    llm = FakeJudgeLLM(PASS, FAIL, PASS, PASS)

    results = await grade_all([case("K01")], {"K01": label("K01")}, judge(llm), repeats=2)

    [result] = results
    assert [v.passed for v in result.faithfulness] == [True, True]
    assert [v.passed for v in result.correctness] == [False, True]
    # Faithfulness is graded against the stored sources, as the answer model saw them.
    assert "[1] Servlet > Port (https://docs.spring.io/x)\nSet server.port." in llm.prompts[0]


def test_agreement_leaves_judge_errors_out_and_counts_them() -> None:
    pairs = [
        (verdict(True), "pass"),
        (verdict(False), "fail"),
        (verdict(True), "fail"),
        (verdict(None), "pass"),
    ]

    agreement = agreement_of(pairs, seed=1)

    assert (agreement.answers, agreement.judge_errors) == (3, 1)
    assert agreement.agreement == pytest.approx(2 / 3)
    assert (agreement.both_pass, agreement.both_fail, agreement.judge_pass_human_fail) == (1, 1, 1)
    assert agreement.kappa == pytest.approx(0.4)
    assert agreement.human_pass_rate == pytest.approx(1 / 3)


def test_consistency_compares_the_first_two_repeats() -> None:
    runs = [
        [verdict(True), verdict(True)],
        [verdict(False), verdict(True)],
        [verdict(False), verdict(False)],
        [verdict(None), verdict(True)],  # an unreadable reply cannot be compared
    ]

    consistency = consistency_of(runs)

    assert consistency is not None
    assert consistency.answers == 3
    assert consistency.same_verdict == pytest.approx(2 / 3)


def test_consistency_needs_two_repeats() -> None:
    assert consistency_of([[verdict(True)]]) is None


@pytest.mark.anyio
async def test_report_and_summary_list_the_disagreements() -> None:
    llm = FakeJudgeLLM(PASS, PASS, PASS, FAIL)
    cases = [case("K01"), case("K02")]
    labels = {"K01": label("K01", correctness="fail"), "K02": label("K02")}
    results = await grade_all(cases, labels, judge(llm), repeats=1)

    report = build_calibration_report(results, metadata={"rubric_version": "answer_v2"}, seed=1)
    summary = format_calibration_summary(report)

    assert report.correctness.judge_pass_human_fail == 1
    assert report.correctness.judge_fail_human_pass == 1
    assert "K01 correctness: judge pass, human fail" in summary
    assert "K02 correctness: judge fail, human pass: server.address is missing" in summary


@pytest.mark.anyio
async def test_every_answer_needs_a_label() -> None:
    with pytest.raises(ValueError, match="K02"):
        await grade_all(
            [case("K01"), case("K02")], {"K01": label("K01")}, judge(FakeJudgeLLM()), repeats=1
        )


def test_report_is_named_after_rubric_and_judge_model() -> None:
    assert report_path("answer_v2", "anthropic/claude-haiku-5.5") == Path(
        "evals/reports/calibration_answer_v2_anthropic_claude-haiku-5.5.json"
    )


def test_a_report_against_model_labels_says_so_in_its_name() -> None:
    path = report_path("answer_v2", "anthropic/claude-haiku-5.5", MODEL_LABELS_FILE)

    assert path.name == (
        "calibration_answer_v2_anthropic_claude-haiku-5.5_vs_labels_v1_claude-opus-5-5.json"
    )


def test_labels_are_human_unless_they_say_otherwise() -> None:
    assert label("K01").labeller == "human"


def test_judge_flags_override_only_what_is_given() -> None:
    base = Settings(_env_file=None, database_url="postgresql://x/y")  # type: ignore[call-arg]

    changed = judge_settings(base, model="qwen/qwen4-35b-a3b", routing_provider="", effort=None)

    assert changed.judge_model == "qwen/qwen4-35b-a3b"
    assert changed.judge_routing_provider is None  # empty: let OpenRouter choose
    assert changed.judge_effort == base.judge_effort
    assert judge_settings(base, model=None, routing_provider=None, effort=None) == base


class EmptyThenPassLLM:
    """The first reply has no text (reasoning used up the budget), later ones pass."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        self.calls += 1
        if self.calls == 1:
            raise EmptyCompletionError("OpenRouter returned no text (finish_reason=length)")
        return Completion(PASS, "fake-judge", 500, 40, 60, 0.0001, 9.0, "STOP", "Anthropic")


@pytest.mark.anyio
async def test_a_reply_without_text_is_a_judge_error_not_a_crash() -> None:
    results = await grade_all(
        [case("K01")], {"K01": label("K01")}, judge(EmptyThenPassLLM()), repeats=1
    )  # type: ignore[arg-type]

    [result] = results
    assert result.faithfulness[0].passed is None
    assert "no text" in result.faithfulness[0].reasoning
    assert result.correctness[0].passed is True


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.mark.anyio
async def test_a_paced_client_keeps_requests_under_the_limit() -> None:
    clock = Clock()
    inner = FakeJudgeLLM(PASS, PASS, PASS)
    paced = PacedClient(inner, requests_per_minute=20, monotonic=clock.monotonic, sleep=clock.sleep)

    for _ in range(3):
        await paced.complete(system="s", prompt="p", max_output_tokens=10)

    assert clock.slept == [3.0, 3.0]  # 60 s / 20 requests, nothing before the first
    assert len(inner.prompts) == 3
