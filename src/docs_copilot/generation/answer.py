"""Answer one question: retrieve chunks, build the prompt, call the LLM, parse the citations.

Retrieval is passed in as an async function, so this module knows nothing about the database or
the embedding API, and tests can hand it a list of chunks.
"""

import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from docs_copilot.generation.citations import ParsedAnswer, parse_answer
from docs_copilot.generation.llm_client import Completion, LLMClient
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER, build_user_prompt
from docs_copilot.logging_setup import log_event, log_fields
from docs_copilot.retrieval.vector import RetrievedChunk

logger = logging.getLogger(__name__)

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
    chunks = await retrieve(question)
    retrieval_ms = (time.perf_counter() - started) * 1000

    if not chunks:
        # Nothing to answer from: say so without paying for a model call.
        not_found = ParsedAnswer(text=NOT_FOUND_ANSWER, citations=[], answered=False)
        result = AskResult(question, not_found, [], None, retrieval_ms)
    else:
        completion = await llm.complete(
            system=system_prompt,
            prompt=build_user_prompt(question, chunks),
            max_output_tokens=max_output_tokens,
        )
        if completion.finish_reason == "MAX_TOKENS":
            log_event(
                logger,
                "answer.truncated",
                level=logging.WARNING,
                max_output_tokens=max_output_tokens,
            )
        answer = parse_answer(completion.text, chunks)
        result = AskResult(question, answer, chunks, completion, retrieval_ms)

    log_ask_done(result, total_ms=(time.perf_counter() - started) * 1000, log_question=log_question)
    return result


def log_ask_done(result: AskResult, *, total_ms: float, log_question: bool) -> None:
    """The one line per question to analyse: what was retrieved, cited, how long and how much.

    The question itself is identified by its length and a short checksum, so repeated
    questions can be counted without storing what a user typed.
    """
    completion = result.completion
    question_fields: dict[str, object] = {
        "question_chars": len(result.question),
        "question_sha256": hashlib.sha256(result.question.encode()).hexdigest()[:12],
    }
    if log_question:
        question_fields["question"] = result.question
    log_fields(
        logger,
        "ask.done",
        question_fields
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
