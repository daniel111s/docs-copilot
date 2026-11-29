"""Embedding client tests. respx replaces the Voyage API, and time is a fake clock."""

import json

import httpx
import pytest
import respx

from docs_copilot.embeddings import (
    EmbeddingError,
    InputType,
    RateLimiter,
    VoyageEmbedder,
    make_batches,
)

URL = "https://api.voyageai.com/v1/embeddings"


def count_words(text: str) -> int:
    return len(text.split())


class FakeClock:
    """A clock that moves forward only when something sleeps, so tests never wait."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def vector(seed: float) -> list[float]:
    return [seed, seed + 0.1, seed + 0.2]


def voyage_response(texts: list[str], *, shuffle: bool = False) -> httpx.Response:
    items = [{"object": "embedding", "embedding": vector(i), "index": i} for i in range(len(texts))]
    if shuffle:
        items.reverse()  # the API returns an index; the client must not rely on the order
    body = {"object": "list", "data": items, "model": "voyage-4-lite", "usage": {"total_tokens": 7}}
    return httpx.Response(200, json=body)


def respond_to_each_request(request: httpx.Request) -> httpx.Response:
    return voyage_response(json.loads(request.content)["input"])


def make_embedder(
    client: httpx.Client, clock: FakeClock, *, max_texts: int = 128, max_tokens: int = 1000
) -> VoyageEmbedder:
    return VoyageEmbedder(
        client,
        api_key="test-key",
        url=URL,
        model="voyage-4-lite",
        dimensions=3,
        max_batch_texts=max_texts,
        max_batch_tokens=max_tokens,
        count_tokens=count_words,
        rate_limiter=RateLimiter(2000, 1_000_000, clock=clock.time, sleep=clock.sleep),
        sleep=clock.sleep,
    )


# Batching


def test_batches_respect_the_text_limit() -> None:
    batches = make_batches(["a", "b", "c", "d", "e"], count_words, max_texts=2, max_tokens=100)

    assert [batch.texts for batch in batches] == [["a", "b"], ["c", "d"], ["e"]]


def test_batches_respect_the_token_limit() -> None:
    texts = ["one two three", "four five", "six seven eight nine"]

    batches = make_batches(texts, count_words, max_texts=10, max_tokens=5)

    assert [batch.texts for batch in batches] == [texts[:2], texts[2:]]
    assert [batch.tokens for batch in batches] == [5, 4]


def test_a_text_larger_than_one_batch_is_rejected() -> None:
    with pytest.raises(EmbeddingError, match="6 tokens"):
        make_batches(["a b c d e f"], count_words, max_texts=10, max_tokens=5)


# Rate limiter


def test_limiter_waits_when_the_requests_per_minute_are_used_up() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2, 1_000_000, clock=clock.time, sleep=clock.sleep)

    limiter.wait_for(1)
    limiter.wait_for(1)
    limiter.wait_for(1)  # third request in the same minute

    assert clock.sleeps == [60.0]


def test_limiter_waits_when_the_tokens_per_minute_are_used_up() -> None:
    clock = FakeClock()
    limiter = RateLimiter(100, 10_000, clock=clock.time, sleep=clock.sleep)

    limiter.wait_for(8_000)
    clock.now = 20.0
    limiter.wait_for(8_000)  # 16,000 tokens would exceed 10,000 within the minute

    assert clock.sleeps == [40.0]  # until the first request is 60 seconds old


# Client


@respx.mock
def test_request_body_and_vectors_in_input_order() -> None:
    route = respx.post(URL).mock(return_value=voyage_response(["a", "b"], shuffle=True))

    with httpx.Client() as client:
        vectors = make_embedder(client, FakeClock()).embed(["a", "b"], InputType.DOCUMENT)

    sent = json.loads(route.calls[0].request.content)
    assert sent == {
        "input": ["a", "b"],
        "model": "voyage-4-lite",
        "input_type": "document",
        "truncation": False,
        "output_dimension": 3,
    }
    assert route.calls[0].request.headers["Authorization"] == "Bearer test-key"
    assert vectors == [vector(0), vector(1)]


@respx.mock
def test_texts_are_sent_in_batches_and_usage_is_added_up() -> None:
    route = respx.post(URL).mock(side_effect=respond_to_each_request)

    with httpx.Client() as client:
        embedder = make_embedder(client, FakeClock(), max_texts=2)
        vectors = embedder.embed(["a", "b", "c"], InputType.DOCUMENT)

    assert route.call_count == 2
    assert len(vectors) == 3
    assert embedder.total_tokens == 14  # 7 reported by each of the two responses


@respx.mock
def test_rate_limit_answer_is_retried_after_the_retry_after_header() -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "2"}, json={"detail": "slow down"}),
            voyage_response(["a"]),
        ]
    )
    clock = FakeClock()

    with httpx.Client() as client:
        vectors = make_embedder(client, clock).embed(["a"], InputType.DOCUMENT)

    assert vectors == [vector(0)]
    assert clock.sleeps == [2.0]


@respx.mock
def test_server_errors_are_retried_with_exponential_backoff() -> None:
    respx.post(URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(500), voyage_response(["a"])]
    )
    clock = FakeClock()

    with httpx.Client() as client:
        make_embedder(client, clock).embed(["a"], InputType.DOCUMENT)

    assert clock.sleeps == [1.0, 2.0]


@respx.mock
def test_client_error_is_not_retried_and_shows_the_api_message() -> None:
    route = respx.post(URL).mock(
        return_value=httpx.Response(400, json={"detail": "input is too long"})
    )

    with httpx.Client() as client, pytest.raises(EmbeddingError, match="input is too long"):
        make_embedder(client, FakeClock()).embed(["a"], InputType.DOCUMENT)

    assert route.call_count == 1


@respx.mock
def test_gives_up_after_the_last_retry() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(503))

    with httpx.Client() as client, pytest.raises(EmbeddingError, match="503"):
        make_embedder(client, FakeClock()).embed(["a"], InputType.DOCUMENT)

    assert route.call_count == 6  # first try plus 5 retries


@respx.mock
def test_vector_of_the_wrong_size_is_rejected() -> None:
    body = {"data": [{"embedding": [0.1, 0.2], "index": 0}], "usage": {"total_tokens": 1}}
    respx.post(URL).mock(return_value=httpx.Response(200, json=body))

    with httpx.Client() as client, pytest.raises(EmbeddingError, match="2 dimensions"):
        make_embedder(client, FakeClock()).embed(["a"], InputType.DOCUMENT)


def test_empty_input_makes_no_request() -> None:
    with httpx.Client() as client:
        assert make_embedder(client, FakeClock()).embed([], InputType.DOCUMENT) == []
