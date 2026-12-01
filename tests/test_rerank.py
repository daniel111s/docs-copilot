"""Reranker client tests. respx replaces the Voyage API; sleeps are recorded, not waited."""

import json

import httpx
import pytest
import respx
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.retrieval.rerank import RerankError, VoyageReranker, create_reranker
from docs_copilot.retrieval.vector import RetrievedChunk

URL = "https://api.voyageai.com/v1/rerank"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class RecordedSleep:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def chunk(chunk_id: int, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id, "web/a.html", "https://x/web/a.html", ("A",), f"Text {chunk_id}.", score
    )


def ids(chunks: list[RetrievedChunk]) -> list[int]:
    return [c.chunk_id for c in chunks]


def voyage_response(scores_by_index: list[tuple[int, float]]) -> httpx.Response:
    """A Voyage answer. Voyage sorts `data` best first; tests may send any order."""
    data = [{"index": index, "relevance_score": score} for index, score in scores_by_index]
    return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 42}})


def make_reranker(http: httpx.AsyncClient, sleep: RecordedSleep | None = None) -> VoyageReranker:
    return VoyageReranker(
        http, api_key="test-key", url=URL, model="rerank-3", sleep=sleep or RecordedSleep()
    )


@pytest.mark.anyio
@respx.mock
async def test_question_and_chunk_texts_are_sent_in_candidate_order() -> None:
    route = respx.post(URL).mock(return_value=voyage_response([(1, 0.9), (0, 0.2)]))

    async with httpx.AsyncClient() as http:
        await make_reranker(http).rerank("How do I set the port?", [chunk(7), chunk(3)], k=2)

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-key"
    assert json.loads(request.content) == {
        "query": "How do I set the port?",
        "documents": ["Text 7.", "Text 3."],
        "model": "rerank-3",
        "top_k": 2,
        "truncation": False,
    }


@pytest.mark.anyio
@respx.mock
async def test_chunks_come_back_in_the_rerankers_order_with_its_scores() -> None:
    # index points into the list that was sent: 2 is chunk 30, 0 is chunk 10.
    respx.post(URL).mock(return_value=voyage_response([(0, 0.1), (2, 0.8), (1, 0.4)]))

    async with httpx.AsyncClient() as http:
        reranked = await make_reranker(http).rerank("q", [chunk(10), chunk(20), chunk(30)], k=3)

    assert ids(reranked) == [30, 20, 10]
    assert [c.score for c in reranked] == [0.8, 0.4, 0.1]


@pytest.mark.anyio
@respx.mock
async def test_equal_scores_keep_the_candidate_order() -> None:
    respx.post(URL).mock(return_value=voyage_response([(1, 0.5), (0, 0.5)]))

    async with httpx.AsyncClient() as http:
        reranked = await make_reranker(http).rerank("q", [chunk(10), chunk(20)], k=2)

    assert ids(reranked) == [10, 20]


@pytest.mark.anyio
@respx.mock
async def test_top_k_is_never_more_than_the_candidates() -> None:
    route = respx.post(URL).mock(return_value=voyage_response([(0, 0.9)]))

    async with httpx.AsyncClient() as http:
        reranked = await make_reranker(http).rerank("q", [chunk(1)], k=5)

    assert ids(reranked) == [1]
    assert json.loads(route.calls.last.request.content)["top_k"] == 1


@pytest.mark.anyio
@respx.mock
async def test_no_candidates_means_no_request() -> None:
    route = respx.post(URL)

    async with httpx.AsyncClient() as http:
        assert await make_reranker(http).rerank("q", [], k=5) == []

    assert route.call_count == 0


@pytest.mark.anyio
async def test_k_must_be_positive() -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(ValueError, match="k"):
            await make_reranker(http).rerank("q", [chunk(1)], k=0)


@pytest.mark.anyio
@respx.mock
@pytest.mark.parametrize(
    ("scores_by_index", "problem"),
    [
        ([(0, 0.9), (5, 0.1)], "index 5"),  # not one of the chunks sent
        ([(0, 0.9), (0, 0.1)], "twice"),
        ([(0, 0.9)], "1 results"),  # asked for 2
    ],
)
async def test_an_answer_that_does_not_match_the_request_is_rejected(
    scores_by_index: list[tuple[int, float]], problem: str
) -> None:
    respx.post(URL).mock(return_value=voyage_response(scores_by_index))

    async with httpx.AsyncClient() as http:
        with pytest.raises(RerankError, match=problem):
            await make_reranker(http).rerank("q", [chunk(1), chunk(2)], k=2)


@pytest.mark.anyio
@respx.mock
async def test_an_answer_of_the_wrong_shape_is_rejected() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"results": []}))

    async with httpx.AsyncClient() as http:
        with pytest.raises(RerankError, match="unexpected answer"):
            await make_reranker(http).rerank("q", [chunk(1)], k=1)


@pytest.mark.anyio
@respx.mock
async def test_rate_limit_answer_is_retried_after_the_retry_after_header() -> None:
    respx.post(URL).mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "3"}), voyage_response([(0, 1)])]
    )
    sleep = RecordedSleep()

    async with httpx.AsyncClient() as http:
        reranked = await make_reranker(http, sleep).rerank("q", [chunk(1)], k=1)

    assert ids(reranked) == [1]
    assert sleep.seconds == [3.0]


@pytest.mark.anyio
@respx.mock
async def test_client_error_is_not_retried_and_shows_the_api_message() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(400, json={"detail": "too long"}))

    async with httpx.AsyncClient() as http:
        with pytest.raises(RerankError, match="too long"):
            await make_reranker(http).rerank("q", [chunk(1)], k=1)

    assert route.call_count == 1


@pytest.mark.anyio
@respx.mock
async def test_gives_up_after_the_last_retry() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(503))

    async with httpx.AsyncClient() as http:
        with pytest.raises(RerankError, match="503"):
            await make_reranker(http).rerank("q", [chunk(1)], k=1)

    assert route.call_count == 6  # first try plus 5 retries


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, database_url="postgresql://x/y", **values)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_factory_needs_the_voyage_key() -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(RerankError, match="VOYAGE_API_KEY"):
            create_reranker(settings(voyage_api_key=None), http)


@pytest.mark.anyio
async def test_factory_builds_a_voyage_reranker_from_the_settings() -> None:
    async with httpx.AsyncClient() as http:
        reranker = create_reranker(settings(voyage_api_key=SecretStr("k")), http)

    assert reranker.model == "rerank-3"
    assert reranker.url == URL
