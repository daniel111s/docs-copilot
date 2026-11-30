"""Request and response bodies of the API. pydantic validates the input and documents both in
the generated OpenAPI schema (/docs)."""

from typing import Annotated

from pydantic import BaseModel, StringConstraints

from docs_copilot.generation.answer import AskResult

MAX_QUESTION_CHARS = 1000

# Spaces around the question are removed first, so "   " counts as empty and is rejected.
Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]


class AskRequest(BaseModel):
    question: Question


class CitationOut(BaseModel):
    number: int  # the [n] used in the answer text
    chunk_id: int
    heading_path: list[str]
    url: str


class LLMUsage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cost_usd: float  # at list price
    latency_ms: float


class AskResponse(BaseModel):
    answer: str
    answered: bool  # False when the documentation does not contain the answer
    citations: list[CitationOut]  # only the sources the answer cites
    retrieval_ms: float
    llm: LLMUsage | None  # None when the model was not called (nothing was retrieved)


def to_response(result: AskResult) -> AskResponse:
    completion = result.completion
    return AskResponse(
        answer=result.answer.text,
        answered=result.answer.answered,
        citations=[
            CitationOut(
                number=citation.number,
                chunk_id=citation.chunk.chunk_id,
                heading_path=list(citation.chunk.heading_path),
                url=citation.chunk.source_url,
            )
            for citation in result.answer.citations
        ],
        retrieval_ms=result.retrieval_ms,
        llm=None
        if completion is None
        else LLMUsage(
            model=completion.model,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            thinking_tokens=completion.thinking_tokens,
            cost_usd=completion.cost_usd,
            latency_ms=completion.latency_ms,
        ),
    )
