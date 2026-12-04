"""API tests. The real pipeline is replaced through FastAPI dependency overrides, so there is no
network, no database and no startup (httpx's ASGITransport does not run the lifespan)."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable

import httpx
import psycopg
import pytest

from docs_copilot.api.main import app, get_answerer, get_database_check
from docs_copilot.embeddings import EmbeddingError
from docs_copilot.generation.answer import AskResult
from docs_copilot.generation.citations import Citation, InvalidCitationError, ParsedAnswer
from docs_copilot.generation.llm_client import Completion, LLMError
from docs_copilot.generation.prompt import NOT_FOUND_ANSWER
from docs_copilot.logging_setup import ContextFilter
from docs_copilot.retrieval.rerank import RerankError
from docs_copilot.retrieval.vector import RetrievedChunk

URL = "https://docs.spring.io/spring-boot/3.5/reference/web/servlet.html"
PORT = RetrievedChunk(1, "web/servlet.html", URL, ("Servlet", "Port"), "Set server.port.", 0.6)
ADDRESS = RetrievedChunk(2, "web/servlet.html", URL, ("Servlet", "Address"), "server.address", 0.5)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http
    app.dependency_overrides.clear()


def answer_with(result: AskResult) -> Callable[[str], Awaitable[AskResult]]:
    async def answer(question: str) -> AskResult:
        return result

    return answer


def answer_raising(error: Exception) -> Callable[[str], Awaitable[AskResult]]:
    async def answer(question: str) -> AskResult:
        raise error

    return answer


def use_answerer(answer: Callable[[str], Awaitable[AskResult]]) -> None:
    app.dependency_overrides[get_answerer] = lambda: answer


ANSWERED = AskResult(
    question="How do I change the port?",
    answer=ParsedAnswer("Set server.port [1].", [Citation(1, PORT)], answered=True),
    chunks=[PORT, ADDRESS],
    completion=Completion("Set server.port [1].", "gemini", 900, 30, 0, 0.00034, 410.0, "STOP"),
    retrieval_ms=85.0,
)


@pytest.mark.anyio
async def test_answer_with_cited_sources_and_usage(client: httpx.AsyncClient) -> None:
    use_answerer(answer_with(ANSWERED))

    response = await client.post("/ask", json={"question": "How do I change the port?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Set server.port [1].",
        "answered": True,
        "citations": [
            {"number": 1, "chunk_id": 1, "heading_path": ["Servlet", "Port"], "url": URL}
        ],
        "retrieval_ms": 85.0,
        "llm": {
            "model": "gemini",
            "input_tokens": 900,
            "output_tokens": 30,
            "thinking_tokens": 0,
            "cost_usd": 0.00034,
            "latency_ms": 410.0,
        },
    }


@pytest.mark.anyio
async def test_not_found_answer_has_no_citations_and_no_model_usage(
    client: httpx.AsyncClient,
) -> None:
    not_found = ParsedAnswer(NOT_FOUND_ANSWER, [], answered=False)
    use_answerer(answer_with(AskResult("Helm?", not_found, [], None, 40.0)))

    response = await client.post("/ask", json={"question": "Helm?"})

    body = response.json()
    assert response.status_code == 200
    assert body["answered"] is False
    assert body["answer"] == NOT_FOUND_ANSWER
    assert body["citations"] == []
    assert body["llm"] is None


@pytest.mark.anyio
async def test_question_is_passed_without_surrounding_spaces(client: httpx.AsyncClient) -> None:
    questions: list[str] = []

    async def answer(question: str) -> AskResult:
        questions.append(question)
        return ANSWERED

    use_answerer(answer)

    await client.post("/ask", json={"question": "  How do I change the port?  "})

    assert questions == ["How do I change the port?"]


@pytest.mark.anyio
@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
async def test_empty_or_too_long_question_is_rejected(
    client: httpx.AsyncClient, question: str
) -> None:
    use_answerer(answer_raising(AssertionError("must not be called")))

    response = await client.post("/ask", json={"question": question})

    assert response.status_code == 422


@pytest.mark.anyio
async def test_made_up_citation_is_a_bad_gateway(client: httpx.AsyncClient) -> None:
    use_answerer(answer_raising(InvalidCitationError("answer cites [7], but only 5 sources")))

    response = await client.post("/ask", json={"question": "Port?"})

    assert response.status_code == 502
    assert "source" in response.json()["detail"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error",
    [
        LLMError("HTTP 429: quota exceeded"),
        EmbeddingError("gave up after 5 retries"),
        RerankError("HTTP 400: too long"),
        psycopg.OperationalError("connection refused"),
    ],
)
async def test_unavailable_dependency_is_service_unavailable(
    client: httpx.AsyncClient, error: Exception
) -> None:
    use_answerer(answer_raising(error))

    response = await client.post("/ask", json={"question": "Port?"})

    assert response.status_code == 503
    # Internal details (hosts, keys in URLs, quotas) stay in the server log.
    assert str(error) not in response.text


@pytest.mark.anyio
async def test_health_is_ok_when_the_database_answers(client: httpx.AsyncClient) -> None:
    async def database_ok() -> None:
        return None

    app.dependency_overrides[get_database_check] = lambda: database_ok

    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_health_fails_when_the_database_does_not_answer(client: httpx.AsyncClient) -> None:
    async def database_down() -> None:
        raise psycopg.OperationalError("connection refused")

    app.dependency_overrides[get_database_check] = lambda: database_down

    response = await client.get("/health")

    assert response.status_code == 503


@pytest.mark.anyio
async def test_every_response_has_a_request_id_that_its_log_lines_carry(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    async def answer(question: str) -> AskResult:
        logging.getLogger("docs_copilot.test").info("inside the request")
        return ANSWERED

    use_answerer(answer)
    context = ContextFilter()
    caplog.handler.addFilter(context)  # what configure_logging adds to its own handlers

    with caplog.at_level(logging.INFO):
        first = await client.post("/ask", json={"question": "How do I change the port?"})
        second = await client.post("/ask", json={"question": "How do I change the port?"})

    caplog.handler.removeFilter(context)
    request_id = first.headers["X-Request-ID"]
    assert len(request_id) == 32
    assert second.headers["X-Request-ID"] != request_id
    line = next(r for r in caplog.records if r.getMessage() == "inside the request")
    assert line.request_id == request_id
