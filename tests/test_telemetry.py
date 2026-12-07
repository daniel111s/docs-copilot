"""Tracing: the Langfuse exporter settings, the spans of one question, trace ids in the logs.

The spans go to an in-memory exporter, so nothing is sent anywhere.
"""

import base64
import json
import logging
from collections.abc import Iterator

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.generation.answer import Retriever, answer_question
from docs_copilot.generation.llm_client import Completion, LLMError
from docs_copilot.logging_setup import ContextFilter, JsonFormatter, request_context
from docs_copilot.retrieval.vector import RetrievedChunk
from docs_copilot.telemetry import langfuse_export

URL = "https://docs.spring.io/spring-boot/3.5/reference/web/servlet.html"
CHUNKS = [
    RetrievedChunk(1, "web/servlet.html", URL, ("Servlet", "Port"), "Set server.port.", 0.6),
    RetrievedChunk(2, "web/servlet.html", URL, ("Servlet", "Address"), "Set server.address.", 0.5),
]
QUESTION = "How do I change the port?"

# The OpenTelemetry API accepts one global tracer provider per process, so the tests share one
# that writes to memory, and each test starts with an empty exporter.
EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)


@pytest.fixture(autouse=True)
def empty_exporter() -> Iterator[None]:
    EXPORTER.clear()
    yield
    EXPORTER.clear()


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class FakeLLM:
    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        return Completion(
            "Set server.port [1].",
            "google/gemini-3.5-flash-lite",
            900,
            40,
            5,
            0.00031,
            850.0,
            "STOP",
            provider="Google AI Studio",
        )


class BrokenLLM:
    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        raise LLMError("provider is down")


def retriever(chunks: list[RetrievedChunk]) -> Retriever:
    async def retrieve(question: str) -> list[RetrievedChunk]:
        return chunks

    return retrieve


def spans_by_name() -> dict[str, ReadableSpan]:
    return {span.name: span for span in EXPORTER.get_finished_spans()}


def settings(**values: object) -> Settings:
    # _env_file=None: the developer's real .env (with real keys) must not change the result.
    return Settings(_env_file=None, database_url="postgresql://u:p@localhost/db", **values)  # type: ignore[arg-type]


def test_without_langfuse_keys_nothing_is_exported() -> None:
    assert langfuse_export(settings()) is None


def test_the_langfuse_endpoint_and_headers_follow_its_otlp_docs() -> None:
    export = langfuse_export(
        settings(
            langfuse_public_key="pk-lf-1",
            langfuse_secret_key=SecretStr("sk-lf-2"),
            langfuse_host="https://cloud.langfuse.com/",
        )
    )

    assert export is not None
    assert export.endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    token = base64.b64encode(b"pk-lf-1:sk-lf-2").decode()
    assert export.headers == {
        "Authorization": f"Basic {token}",
        "x-langfuse-ingestion-version": "4",
    }


def test_an_empty_langfuse_host_means_the_eu_cloud() -> None:
    assert settings(langfuse_host="").langfuse_host == "https://cloud.langfuse.com"


@pytest.mark.anyio
async def test_a_question_is_one_trace_with_retrieval_and_generation_inside() -> None:
    with request_context("req-1"):
        await answer_question(
            QUESTION,
            retrieve=retriever(CHUNKS),
            llm=FakeLLM(),
            system_prompt="Answer from sources.",
            max_output_tokens=256,
        )

    spans = spans_by_name()
    ask, retrieve, generation = spans["ask"], spans["retrieve"], spans["generation"]
    assert ask.parent is None
    assert retrieve.parent is not None and retrieve.parent.span_id == ask.context.span_id
    assert generation.parent is not None and generation.parent.span_id == ask.context.span_id
    assert len({span.context.trace_id for span in spans.values()}) == 1

    assert ask.attributes is not None
    assert ask.attributes["langfuse.trace.name"] == "ask"
    assert ask.attributes["request_id"] == "req-1"
    assert ask.attributes["answered"] is True
    assert retrieve.attributes is not None
    assert retrieve.attributes["langfuse.observation.type"] == "retriever"
    assert retrieve.attributes["retrieval.chunks"] == 2


@pytest.mark.anyio
async def test_the_generation_span_carries_model_tokens_and_cost() -> None:
    await answer_question(
        QUESTION,
        retrieve=retriever(CHUNKS),
        llm=FakeLLM(),
        system_prompt="Answer from sources.",
        max_output_tokens=256,
    )

    attributes = spans_by_name()["generation"].attributes
    assert attributes is not None
    assert attributes["langfuse.observation.type"] == "generation"
    assert attributes["gen_ai.request.model"] == "google/gemini-3.5-flash-lite"
    assert attributes["gen_ai.usage.input_tokens"] == 900
    assert attributes["gen_ai.usage.output_tokens"] == 45  # visible answer plus thinking
    assert attributes["gen_ai.usage.cost"] == 0.00031
    assert attributes["gen_ai.response.finish_reasons"] == ("STOP",)
    assert attributes["llm.provider"] == "Google AI Studio"


@pytest.mark.anyio
async def test_question_and_answer_text_are_sent_only_when_logging_questions() -> None:
    await answer_question(
        QUESTION,
        retrieve=retriever(CHUNKS),
        llm=FakeLLM(),
        system_prompt="Answer from sources.",
        max_output_tokens=256,
    )
    private = spans_by_name()
    EXPORTER.clear()
    await answer_question(
        QUESTION,
        retrieve=retriever(CHUNKS),
        llm=FakeLLM(),
        system_prompt="Answer from sources.",
        max_output_tokens=256,
        log_question=True,
    )
    shared = spans_by_name()

    all_private_values = [
        str(value) for span in private.values() for value in (span.attributes or {}).values()
    ]
    assert not any(QUESTION in value for value in all_private_values)
    assert not any("server.port [1]" in value for value in all_private_values)
    assert private["ask"].attributes is not None
    assert private["ask"].attributes["question_chars"] == len(QUESTION)

    assert shared["ask"].attributes is not None
    assert json.loads(str(shared["ask"].attributes["langfuse.observation.input"])) == QUESTION
    assert json.loads(str(shared["ask"].attributes["langfuse.observation.output"])) == (
        "Set server.port [1]."
    )


@pytest.mark.anyio
async def test_a_failed_model_call_is_an_error_span() -> None:
    with pytest.raises(LLMError):
        await answer_question(
            QUESTION,
            retrieve=retriever(CHUNKS),
            llm=BrokenLLM(),
            system_prompt="Answer from sources.",
            max_output_tokens=256,
        )

    spans = spans_by_name()
    assert spans["generation"].status.status_code == StatusCode.ERROR
    assert spans["ask"].status.status_code == StatusCode.ERROR
    # Only the error type leaves the service: a provider's message can quote the request.
    assert spans["generation"].status.description == "LLMError"
    for span in spans.values():
        assert span.events == ()
        assert "provider is down" not in str(span.status.description)


@pytest.mark.anyio
async def test_no_chunks_means_no_generation_span() -> None:
    await answer_question(
        QUESTION,
        retrieve=retriever([]),
        llm=FakeLLM(),
        system_prompt="Answer from sources.",
        max_output_tokens=256,
    )

    assert set(spans_by_name()) == {"ask", "retrieve"}


def test_a_log_line_inside_a_span_carries_its_trace_id() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "inside", None, None)
    tracer = trace.get_tracer("test")

    with tracer.start_as_current_span("work") as span:
        ContextFilter().filter(record)
    line = json.loads(JsonFormatter().format(record))

    assert line["trace_id"] == format(span.get_span_context().trace_id, "032x")


def test_a_log_line_outside_a_span_has_no_trace_id() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "outside", None, None)

    ContextFilter().filter(record)

    assert "trace_id" not in json.loads(JsonFormatter().format(record))


@pytest.mark.anyio
async def test_fastapi_makes_no_spans_of_its_own() -> None:
    """FastAPI's built-in tracing is off: without it every health check would be a trace."""
    from docs_copilot.api.main import app, get_database_check

    async def database_ok() -> None:
        return None

    app.dependency_overrides[get_database_check] = lambda: database_ok
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert EXPORTER.get_finished_spans() == ()
