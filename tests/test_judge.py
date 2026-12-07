"""The LLM judge with a fake LLM: rubric loading, judge prompts and reading the verdict."""

from pathlib import Path

import pytest

from docs_copilot.generation.llm_client import Completion, EmptyCompletionError
from docs_copilot.retrieval.vector import RetrievedChunk
from evals.judge import (
    CRITERIA_SLOT,
    METRICS,
    Judge,
    JudgeReplyError,
    judge_system_prompt,
    load_rubric,
    parse_reply,
)
from evals.run_answer_evals import DEFAULT_RUBRIC

PROMPTS_DIR = Path("prompts")
URL = "https://docs.spring.io/spring-boot/3.5/reference/web/servlet.html"
CHUNKS = [
    RetrievedChunk(1, "web/servlet.html", URL, ("Servlet", "Port"), "Set server.port.", 0.6),
    RetrievedChunk(2, "web/servlet.html", URL, ("Servlet", "Address"), "Set server.address.", 0.5),
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class FakeLLM:
    """Replies with the prepared texts in order and keeps every call."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str, int]] = []

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        self.calls.append((system, prompt, max_output_tokens))
        return Completion(self.replies.pop(0), "fake-judge", 500, 40, 60, 0.0001, 9.0, "END_TURN")


def make_judge(llm: FakeLLM) -> Judge:
    return Judge(llm, load_rubric(DEFAULT_RUBRIC), PROMPTS_DIR, max_output_tokens=2048)


RUBRICS = Path("evals/rubrics")


def test_default_rubric_is_v2() -> None:
    assert load_rubric(DEFAULT_RUBRIC).version == "answer_v2"
    assert load_rubric(DEFAULT_RUBRIC).correctness.prompt == "judge_correctness_v2"


@pytest.mark.parametrize("name", ["answer_v1.yaml", "answer_v2.yaml"])
def test_every_rubric_fills_the_criteria_of_both_judge_prompts(name: str) -> None:
    rubric = load_rubric(RUBRICS / name)

    assert rubric.version == name.removesuffix(".yaml")
    for metric in METRICS:
        system = judge_system_prompt(PROMPTS_DIR, rubric.of(metric))
        assert CRITERIA_SLOT not in system
        assert rubric.of(metric).pass_if in system
        assert rubric.of(metric).fail_if in system


def test_rubric_without_a_metric_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rubric.yaml"
    path.write_text("version: broken\nfaithfulness:\n  prompt: p\n  description: d\n")

    with pytest.raises(ValueError, match="correctness"):
        load_rubric(path)


def test_prompt_without_the_criteria_slot_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "judge_x_v1.txt").write_text("Grade the answer.")
    metric = load_rubric(DEFAULT_RUBRIC).faithfulness.model_copy(update={"prompt": "judge_x_v1"})

    with pytest.raises(ValueError, match="criteria"):
        judge_system_prompt(tmp_path, metric)


@pytest.mark.parametrize(
    "text",
    [
        '{"reasoning": "All claims are in [1].", "verdict": "pass"}',
        '```json\n{"reasoning": "All claims are in [1].", "verdict": "pass"}\n```',
        'Here is my grade:\n{"reasoning": "All claims are in [1].", "verdict": "pass"}',
    ],
)
def test_reply_is_read_from_json_even_inside_a_fence_or_after_a_sentence(text: str) -> None:
    reply = parse_reply(text)

    assert reply.verdict == "pass"
    assert reply.reasoning == "All claims are in [1]."


def test_fact_lists_of_the_correctness_v2_reply_are_kept() -> None:
    reply = parse_reply(
        '{"core_facts": ["a", "b"], "missing_core": ["b"], "missing_supporting": ["c"],'
        ' "reasoning": "b is missing.", "verdict": "fail"}'
    )

    assert (reply.missing_core, reply.missing_supporting) == (["b"], ["c"])


def test_replies_without_fact_lists_have_empty_lists() -> None:
    reply = parse_reply('{"reasoning": "ok", "verdict": "pass"}')  # the faithfulness prompt

    assert (reply.missing_core, reply.missing_supporting) == ([], [])


@pytest.mark.parametrize(
    "text",
    [
        "The answer is faithful.",  # no JSON at all
        '{"reasoning": "ok", "verdict": "pass"',  # cut off
        '{"reasoning": "ok", "verdict": "mostly"}',  # not a verdict
        '{"verdict": "fail"}',  # no reasoning
    ],
)
def test_unreadable_reply_is_an_error(text: str) -> None:
    with pytest.raises(JudgeReplyError):
        parse_reply(text)


@pytest.mark.anyio
async def test_faithfulness_is_graded_against_the_sources_the_service_was_given() -> None:
    llm = FakeLLM('{"reasoning": "server.port is in [1].", "verdict": "pass"}')

    verdict = await make_judge(llm).grade_faithfulness(
        "How do I change the port?", CHUNKS, "Set server.port [1]."
    )

    system, prompt, max_tokens = llm.calls[0]
    assert "faithfulness" in system
    assert "[1] Servlet > Port" in prompt
    assert "[2] Servlet > Address" in prompt
    assert prompt.endswith("Answer to grade:\nSet server.port [1].")
    assert max_tokens == 2048
    assert verdict.passed is True
    assert verdict.reasoning == "server.port is in [1]."
    assert verdict.cost_usd == pytest.approx(0.0001)


@pytest.mark.anyio
async def test_correctness_is_graded_against_the_reference_answer() -> None:
    llm = FakeLLM('{"reasoning": "server.address is missing.", "verdict": "fail"}')

    verdict = await make_judge(llm).grade_correctness(
        "How do I change the port and the address?",
        "Set server.port and server.address.",
        "Set server.port [1].",
    )

    system, prompt, _ = llm.calls[0]
    assert "correctness" in system
    assert "Reference answer:\nSet server.port and server.address." in prompt
    assert "Sources:" not in prompt  # correctness does not look at retrieval
    assert verdict.passed is False


@pytest.mark.anyio
async def test_missing_facts_from_the_reply_are_kept_in_the_verdict() -> None:
    llm = FakeLLM(
        '{"core_facts": ["port", "address"], "missing_core": ["server.address"],'
        ' "missing_supporting": ["random port"], "reasoning": "No address.", "verdict": "fail"}'
    )

    verdict = await make_judge(llm).grade_correctness("q?", "reference", "answer")

    assert verdict.missing_core == ["server.address"]
    assert verdict.missing_supporting == ["random port"]


@pytest.mark.anyio
async def test_unreadable_reply_is_kept_as_a_judge_error_not_a_fail() -> None:
    llm = FakeLLM("I think it passes.")

    verdict = await make_judge(llm).grade_correctness("q?", "reference", "answer")

    assert verdict.passed is None
    assert "I think it passes." in verdict.reasoning
    assert verdict.cost_usd == pytest.approx(0.0001)  # the call was paid for all the same


class EmptyReplyLLM:
    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        raise EmptyCompletionError("OpenRouter returned no text (finish_reason=length)")


@pytest.mark.anyio
async def test_a_judge_reply_without_text_is_a_judge_error_not_a_crash() -> None:
    # Seen in CI: the judge used its whole budget on reasoning while grading a long answer,
    # which stopped the answer evals before the gate could report.
    judge = Judge(EmptyReplyLLM(), load_rubric(DEFAULT_RUBRIC), PROMPTS_DIR, max_output_tokens=2048)

    verdict = await judge.grade_correctness("q?", "reference", "answer")

    assert verdict.passed is None
    assert "no text" in verdict.reasoning
    assert verdict.cost_usd == 0.0
