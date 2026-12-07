"""Answer one question: retrieve chunks, build the prompt, call the LLM, parse the citations.

Retrieval is passed in as an async function, so this module knows nothing about the database or
the embedding API, and tests can hand it a list of chunks.
"""

import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from docs_copilot.generation.citations import ParsedAnswer, parse_answer
from docs_copilot.generation.llm_client import Completion, LLMClient
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER, build_user_prompt
from docs_copilot.logging_setup import log_event, log_fields, request_id_var
from docs_copilot.retrieval.vector import RetrievedChunk

logger = logging.getLogger(__name__)
# Asked for once; it sends spans to whatever telemetry.configure_tracing set up, or nowhere.
tracer = trace.get_tracer(__name__)

# An async function: question in, chunks out. Called with `await retrieve(question)`.
Retriever = Callable[[str], Awaitable[list[RetrievedChunk]]]


@dataclass(frozen=True)
class AskResult:
    question: str
    answer: ParsedAnswer
    chunks: list[RetrievedChunk]  # everything given to the model, in source-number order
    completion: Completion | None  # None when the model was not called
    retrieval_ms: float


async def answer_question(
    question: str,
    *,
    retrieve: Retriever,
    llm: LLMClient,
    system_prompt: str,
    max_output_tokens: int,
    log_question: bool = False,
) -> AskResult:
    """Raises InvalidCitationError if the model cites a source it was not given.

    Logs one ask.done event per question; its text only with log_question=True.
    """
    started = time.perf_counter()
    # One trace per question. A span records its start and end time; an exception leaving the
    # `with` block marks the span as failed and is re-raised.
    with traced_step("ask") as ask_span:
        ask_span.set_attributes(ask_attributes(question, log_question=log_question))

        with traced_step("retrieve") as retrieve_span:
            retrieve_span.set_attribute("langfuse.observation.type", "retriever")
            chunks = await retrieve(question)
            retrieve_span.set_attribute("retrieval.chunks", len(chunks))
        retrieval_ms = (time.perf_counter() - started) * 1000

        if not chunks:
            # Nothing to answer from: say so without paying for a model call.
            not_found = ParsedAnswer(text=NOT_FOUND_ANSWER, citations=[], answered=False)
            result = AskResult(question, not_found, [], None, retrieval_ms)
        else:
            with traced_step("generation") as generation_span:
                generation_span.set_attribute("langfuse.observation.type", "generation")
                completion = await llm.complete(
                    system=system_prompt,
                    prompt=build_user_prompt(question, chunks),
                    max_output_tokens=max_output_tokens,
                )
                generation_span.set_attributes(generation_attributes(completion))
            if completion.finish_reason == "MAX_TOKENS":
                log_event(
                    logger,
                    "answer.truncated",
                    level=logging.WARNING,
                    max_output_tokens=max_output_tokens,
                )
            answer = parse_answer(completion.text, chunks)
            result = AskResult(question, answer, chunks, completion, retrieval_ms)

        ask_span.set_attributes(result_attributes(result, log_question=log_question))
        log_ask_done(
            result, total_ms=(time.perf_counter() - started) * 1000, log_question=log_question
        )
    return result


@contextmanager
def traced_step(name: str) -> Iterator[Span]:
    """A span for one step. On an exception the span is marked as failed with only the
    exception's type: by default OpenTelemetry would also attach its message and traceback, and
    a provider's error message can quote the request. The details stay in our own logs."""
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except Exception as error:
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            raise


def question_fields(question: str, *, log_question: bool) -> dict[str, str | int]:
    """The question itself only when allowed; otherwise its length and a short checksum, so
    repeated questions can be counted without storing what a user typed."""
    fields: dict[str, str | int] = {
        "question_chars": len(question),
        "question_sha256": hashlib.sha256(question.encode()).hexdigest()[:12],
    }
    if log_question:
        fields["question"] = question
    return fields


def ask_attributes(question: str, *, log_question: bool) -> dict[str, AttributeValue]:
    """Attributes of the root span. Langfuse names the trace after langfuse.trace.name and shows
    langfuse.observation.input as the question (a JSON string, as its OTel mapping expects)."""
    attributes: dict[str, AttributeValue] = {"langfuse.trace.name": "ask"}
    attributes |= question_fields(question, log_question=False)
    if log_question:
        attributes["langfuse.observation.input"] = json.dumps(question)
    request_id = request_id_var.get()
    if request_id is not None:
        attributes["request_id"] = request_id  # the X-Request-ID the API returned
    return attributes


def result_attributes(result: AskResult, *, log_question: bool) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        "answered": result.answer.answered,
        "citations": len(result.answer.citations),
    }
    if log_question:
        attributes["langfuse.observation.output"] = json.dumps(result.answer.text)
    return attributes


def generation_attributes(completion: Completion) -> dict[str, AttributeValue]:
    """OpenTelemetry's gen_ai.* names, which Langfuse reads as model, usage and cost. Thinking
    tokens are billed as output, so they are counted in output tokens here."""
    attributes: dict[str, AttributeValue] = {
        "gen_ai.request.model": completion.model,
        "gen_ai.usage.input_tokens": completion.input_tokens,
        "gen_ai.usage.output_tokens": completion.output_tokens + completion.thinking_tokens,
        "gen_ai.usage.cost": completion.cost_usd,
        "gen_ai.response.finish_reasons": (completion.finish_reason,),
    }
    if completion.provider is not None:
        attributes["llm.provider"] = completion.provider
    return attributes


def log_ask_done(result: AskResult, *, total_ms: float, log_question: bool) -> None:
    """The one line per question to analyse: what was retrieved, cited, how long and how much."""
    completion = result.completion
    log_fields(
        logger,
        "ask.done",
        question_fields(result.question, log_question=log_question)
        | dict(
            chunk_ids=[chunk.chunk_id for chunk in result.chunks],
            scores=[round(chunk.score, 4) for chunk in result.chunks],
            answered=result.answer.answered,
            cited_chunk_ids=[citation.chunk.chunk_id for citation in result.answer.citations],
            retrieval_ms=round(result.retrieval_ms),
            llm_ms=round(completion.latency_ms) if completion is not None else None,
            total_ms=round(total_ms),
            model=completion.model if completion is not None else None,
            input_tokens=completion.input_tokens if completion is not None else None,
            output_tokens=completion.output_tokens if completion is not None else None,
            cost_usd=completion.cost_usd if completion is not None else None,
        ),
    )
