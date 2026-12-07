"""The LLM judge of the answer evals: one binary verdict for faithfulness and one for correctness.

The rubric (evals/rubrics/answer_v2.yaml) says what passes and what fails. Each metric has its
own versioned system prompt in prompts/ with a {criteria} slot, which the rubric fills. Rubrics
and prompts are never edited once used: a change is a new file, so reports stay comparable.

The judge replies with JSON: {"reasoning": "...", "verdict": "pass" | "fail"}, and the
correctness v2 prompt adds the core and supporting facts it found missing. The reasoning
comes first, so the model goes through the claims before it decides. A reply that is not such
JSON, or no reply text at all, is a judge error: it is kept in the report and left out of the
scores, never counted as a fail. A failed call (bad key, retries used up) raises LLMError and
stops the run.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, assert_never

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from docs_copilot.generation.llm_client import EmptyCompletionError, LLMClient
from docs_copilot.generation.prompt import build_user_prompt, load_prompt
from docs_copilot.retrieval.vector import RetrievedChunk
from evals.answer_metrics import Verdict

Metric = Literal["faithfulness", "correctness"]
METRICS: tuple[Metric, ...] = ("faithfulness", "correctness")
CRITERIA_SLOT = "{criteria}"

# From the first "{" to the last "}": the JSON object, also inside a ```json fence.
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class MetricRubric(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str  # version of the judge prompt, e.g. judge_faithfulness_v1
    description: str
    pass_if: str
    fail_if: str


class Rubric(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    faithfulness: MetricRubric
    correctness: MetricRubric

    def of(self, metric: Metric) -> MetricRubric:
        match metric:
            case "faithfulness":
                return self.faithfulness
            case "correctness":
                return self.correctness
            case _:
                assert_never(metric)


def load_rubric(path: Path) -> Rubric:
    """Read and check a rubric file. Raises ValueError (pydantic's ValidationError) if wrong."""
    # safe_load builds only plain data (dicts, lists, strings), never Python objects.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Rubric.model_validate(data)


def criteria_text(rubric: MetricRubric) -> str:
    return f"{rubric.description}\nPass: {rubric.pass_if}\nFail: {rubric.fail_if}"


def judge_system_prompt(prompts_dir: Path, rubric: MetricRubric) -> str:
    """The metric's prompt file with the rubric's criteria in its {criteria} slot.

    str.replace, not str.format: the prompt shows a JSON example, and format would read its
    braces as slots.
    """
    template = load_prompt(prompts_dir, rubric.prompt)
    if CRITERIA_SLOT not in template:
        raise ValueError(f"prompt {rubric.prompt} has no {CRITERIA_SLOT} slot")
    return template.replace(CRITERIA_SLOT, criteria_text(rubric))


def faithfulness_prompt(question: str, chunks: Sequence[RetrievedChunk], answer: str) -> str:
    """The sources exactly as the answer model saw them, then the answer."""
    return f"{build_user_prompt(question, chunks)}\n\nAnswer to grade:\n{answer}"


def correctness_prompt(question: str, reference: str, answer: str) -> str:
    return f"Question: {question}\n\nReference answer:\n{reference}\n\nAnswer to grade:\n{answer}"


class JudgeReply(BaseModel):
    reasoning: str
    verdict: Literal["pass", "fail"]
    # Asked for by judge_correctness_v2 only; other prompts leave them out. Kept in the report
    # so a verdict can be checked by hand, but not scored.
    missing_core: list[str] = []
    missing_supporting: list[str] = []


class JudgeReplyError(ValueError):
    """The judge's reply is not the JSON object the prompt asks for."""


def parse_reply(text: str) -> JudgeReply:
    """Read the verdict. Models sometimes wrap the JSON in a fence or add a sentence before it."""
    match = JSON_OBJECT.search(text)
    if match is None:
        raise JudgeReplyError(f"no JSON object in the judge's reply: {text[:300]!r}")
    try:
        return JudgeReply.model_validate_json(match.group())
    except ValidationError as error:
        problem = error.errors()[0]["msg"]
        raise JudgeReplyError(f"unreadable judge reply ({problem}): {text[:300]!r}") from error


class Judge:
    def __init__(
        self, llm: LLMClient, rubric: Rubric, prompts_dir: Path, *, max_output_tokens: int
    ) -> None:
        self.llm = llm
        self.max_output_tokens = max_output_tokens
        # Built once, so a missing prompt file fails before the first paid call.
        self.system_prompts = {
            metric: judge_system_prompt(prompts_dir, rubric.of(metric)) for metric in METRICS
        }

    async def grade_faithfulness(
        self, question: str, chunks: Sequence[RetrievedChunk], answer: str
    ) -> Verdict:
        return await self.grade("faithfulness", faithfulness_prompt(question, chunks, answer))

    async def grade_correctness(self, question: str, reference: str, answer: str) -> Verdict:
        return await self.grade("correctness", correctness_prompt(question, reference, answer))

    async def grade(self, metric: Metric, prompt: str) -> Verdict:
        try:
            completion = await self.llm.complete(
                system=self.system_prompts[metric],
                prompt=prompt,
                max_output_tokens=self.max_output_tokens,
            )
        except EmptyCompletionError as error:
            # A reply with no text (reasoning used the budget) is the judge failing one grade:
            # counted as a judge error. Other failures (a bad key, retries used up) stop the run.
            return Verdict(passed=None, reasoning=f"judge returned no text: {error}", cost_usd=0.0)
        try:
            reply = parse_reply(completion.text)
        except JudgeReplyError as error:
            return Verdict(
                passed=None,
                reasoning=str(error),
                cost_usd=completion.cost_usd,
                provider=completion.provider,
            )
        return Verdict(
            passed=reply.verdict == "pass",
            reasoning=reply.reasoning,
            cost_usd=completion.cost_usd,
            provider=completion.provider,
            missing_core=reply.missing_core,
            missing_supporting=reply.missing_supporting,
        )
