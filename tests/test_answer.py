"""Question-answering pipeline tests with a fake retriever and a fake LLM."""

import logging

import pytest

from docs_copilot.ask import format_result
from docs_copilot.generation.answer import Retriever, answer_question
from docs_copilot.generation.citations import InvalidCitationError
from docs_copilot.generation.llm_client import Completion
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER
from docs_copilot.retrieval.vector import RetrievedChunk

URL = "https://docs.spring.io/spring-boot/3.5/reference/web/servlet.html"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def chunk(chunk_id: int, heading: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, "web/servlet.html", URL, ("Servlet", heading), content, 0.6)


CHUNKS = [chunk(1, "Port", "Set server.port."), chunk(2, "Address", "Set server.address.")]


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str, int]] = []

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        self.calls.append((system, prompt, max_output_tokens))
        return Completion(self.answer, "fake", 100, 20, 0, 0.0001, 12.0, "STOP")


def retriever(chunks: list[RetrievedChunk]) -> Retriever:
    async def retrieve(question: str) -> list[RetrievedChunk]:
        return chunks

    return retrieve


@pytest.mark.anyio
async def test_answer_uses_the_system_prompt_sources_and_citations() -> None:
    llm = FakeLLM("Set server.port [1].")

    result = await answer_question(
        "How do I change the port?",
        retrieve=retriever(CHUNKS),
        llm=llm,
        system_prompt="Answer only from sources.",
        max_output_tokens=256,
    )

    system, prompt, max_tokens = llm.calls[0]
    assert system == "Answer only from sources."
    assert prompt.startswith("Question: How do I change the port?")
    assert "[2] Servlet > Address" in prompt
    assert max_tokens == 256
    assert result.answer.answered
    assert [c.chunk.chunk_id for c in result.answer.citations] == [1]
    assert result.chunks == CHUNKS
    assert result.completion is not None and result.completion.input_tokens == 100


@pytest.mark.anyio
async def test_no_retrieved_chunks_means_not_found_without_calling_the_model() -> None:
    llm = FakeLLM("should not be used")

    result = await answer_question(
        "Anything?", retrieve=retriever([]), llm=llm, system_prompt="s", max_output_tokens=64
    )

    assert llm.calls == []
    assert not result.answer.answered
    assert result.answer.text == NOT_FOUND_ANSWER
    assert result.completion is None


@pytest.mark.anyio
async def test_made_up_source_number_fails() -> None:
    with pytest.raises(InvalidCitationError):
        await answer_question(
            "Port?",
            retrieve=retriever(CHUNKS),
            llm=FakeLLM("Use server.port [7]."),
            system_prompt="s",
            max_output_tokens=64,
        )


@pytest.mark.anyio
async def test_printed_result_lists_answer_sources_and_usage() -> None:
    result = await answer_question(
        "Port?",
        retrieve=retriever(CHUNKS),
        llm=FakeLLM("Set server.port [1]."),
        system_prompt="s",
        max_output_tokens=64,
    )

    printed = format_result(result)

    assert "Set server.port [1]." in printed
    assert f"[1] Servlet > Port ({URL})" in printed
    assert "[2]" not in printed.split("Sources")[1]  # only cited sources are listed
    assert "100 in" in printed and "$0.000100" in printed


def ask_done(caplog: pytest.LogCaptureFixture) -> dict[str, object]:
    record = next(r for r in caplog.records if getattr(r, "event", None) == "ask.done")
    fields: dict[str, object] = record.fields  # type: ignore[attr-defined]
    return fields


@pytest.mark.anyio
async def test_one_ask_done_event_sums_up_the_question(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        await answer_question(
            "How do I change the port?",
            retrieve=retriever(CHUNKS),
            llm=FakeLLM("Set server.port [1]."),
            system_prompt="s",
            max_output_tokens=256,
        )

    fields = ask_done(caplog)
    assert fields["chunk_ids"] == [1, 2]
    assert fields["scores"] == [0.6, 0.6]
    assert fields["cited_chunk_ids"] == [1]
    assert fields["answered"] is True
    assert (fields["model"], fields["input_tokens"], fields["cost_usd"]) == ("fake", 100, 0.0001)
    assert isinstance(fields["retrieval_ms"], int) and isinstance(fields["total_ms"], int)
    assert fields["question_chars"] == len("How do I change the port?")
    assert len(str(fields["question_sha256"])) == 12
    assert "question" not in fields  # a user's text is logged only when asked for


@pytest.mark.anyio
async def test_the_question_text_is_logged_when_asked_for(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        await answer_question(
            "How do I change the port?",
            retrieve=retriever([]),
            llm=FakeLLM("unused"),
            system_prompt="s",
            max_output_tokens=256,
            log_question=True,
        )

    fields = ask_done(caplog)
    assert fields["question"] == "How do I change the port?"
    assert (fields["answered"], fields["chunk_ids"], fields["model"]) == (False, [], None)
