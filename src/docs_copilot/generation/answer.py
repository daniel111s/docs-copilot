"""Answer one question: retrieve chunks, build the prompt, call the LLM, parse the citations.

Retrieval is passed in as an async function, so this module knows nothing about the database or
the embedding API, and tests can hand it a list of chunks.
"""

import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from docs_copilot.generation.citations import ParsedAnswer, parse_answer
from docs_copilot.generation.llm_client import Completion, LLMClient
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER, build_user_prompt
from docs_copilot.logging_setup import log_event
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
) -> AskResult:
    """Raises InvalidCitationError if the model cites a source it was not given."""
    started = time.perf_counter()
    chunks = await retrieve(question)
    retrieval_ms = (time.perf_counter() - started) * 1000

    if not chunks:
        # Nothing to answer from: say so without paying for a model call.
        not_found = ParsedAnswer(text=NOT_FOUND_ANSWER, citations=[], answered=False)
        return AskResult(question, not_found, [], None, retrieval_ms)

    completion = await llm.complete(
        system=system_prompt,
        prompt=build_user_prompt(question, chunks),
        max_output_tokens=max_output_tokens,
    )
    if completion.finish_reason == "MAX_TOKENS":
        log_event(
            logger, "answer.truncated", level=logging.WARNING, max_output_tokens=max_output_tokens
        )
    answer = parse_answer(completion.text, chunks)
    return AskResult(question, answer, chunks, completion, retrieval_ms)
