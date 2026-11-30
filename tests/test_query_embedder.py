"""Async question embedder tests. respx replaces the Voyage API; sleeps are recorded, not waited."""

import json

import httpx
import pytest
import respx
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.embeddings import EmbeddingError, VoyageQueryEmbedder, create_query_embedder

URL = "https://api.voyageai.com/v1/embeddings"
VECTOR = [0.1, 0.2, 0.3]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class RecordedSleep:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def voyage_response(vector: list[float] = VECTOR) -> httpx.Response:
    body = {"data": [{"embedding": vector, "index": 0}], "usage": {"total_tokens": 6}}
    return httpx.Response(200, json=body)


def make_embedder(
    http: httpx.AsyncClient, sleep: RecordedSleep | None = None
) -> VoyageQueryEmbedder:
    return VoyageQueryEmbedder(
        http,
        api_key="test-key",
        url=URL,
        model="voyage-4-lite",
        dimensions=3,
        sleep=sleep or RecordedSleep(),
    )


@pytest.mark.anyio
@respx.mock
async def test_question_is_sent_as_a_query_and_its_vector_returned() -> None:
    route = respx.post(URL).mock(return_value=voyage_response())

    async with httpx.AsyncClient() as http:
        vector = await make_embedder(http).embed_query("How do I change the port?")

    assert vector == VECTOR
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-key"
    assert json.loads(request.content) == {
        "input": ["How do I change the port?"],
        "model": "voyage-4-lite",
        "input_type": "query",
        "truncation": False,
        "output_dimension": 3,
    }


@pytest.mark.anyio
@respx.mock
async def test_rate_limit_answer_is_retried_after_the_retry_after_header() -> None:
    respx.post(URL).mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "2"}), voyage_response()]
    )
    sleep = RecordedSleep()

    async with httpx.AsyncClient() as http:
        vector = await make_embedder(http, sleep).embed_query("q")

    assert vector == VECTOR
    assert sleep.seconds == [2.0]


@pytest.mark.anyio
@respx.mock
async def test_client_error_is_not_retried_and_shows_the_api_message() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(401, json={"detail": "bad key"}))

    async with httpx.AsyncClient() as http:
        with pytest.raises(EmbeddingError, match="bad key"):
            await make_embedder(http).embed_query("q")

    assert route.call_count == 1


@pytest.mark.anyio
@respx.mock
async def test_gives_up_after_the_last_retry() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(503))

    async with httpx.AsyncClient() as http:
        with pytest.raises(EmbeddingError, match="503"):
            await make_embedder(http).embed_query("q")

    assert route.call_count == 6  # first try plus 5 retries


@pytest.mark.anyio
@respx.mock
async def test_vector_of_the_wrong_size_is_rejected() -> None:
    respx.post(URL).mock(return_value=voyage_response([0.1, 0.2]))

    async with httpx.AsyncClient() as http:
        with pytest.raises(EmbeddingError, match="2 dimensions"):
            await make_embedder(http).embed_query("q")


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, database_url="postgresql://x/y", **values)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_factory_needs_the_voyage_key() -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(EmbeddingError, match="VOYAGE_API_KEY"):
            create_query_embedder(settings(voyage_api_key=None), http)


@pytest.mark.anyio
async def test_factory_builds_a_voyage_query_embedder() -> None:
    async with httpx.AsyncClient() as http:
        embedder = create_query_embedder(settings(voyage_api_key=SecretStr("k")), http)

    assert isinstance(embedder, VoyageQueryEmbedder)
