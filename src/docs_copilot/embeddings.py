"""Text embeddings from Voyage AI, called over plain HTTP with httpx.

Two clients for two jobs:
- VoyageEmbedder (blocking, for ingestion): many documents, split by make_batches into requests
  that respect the API's size limits, paced by RateLimiter, retried on 429 and 5xx.
- VoyageQueryEmbedder (async, for answering): one question per request, so it needs no batching
  and no rate limiter, and it does not block the server while it waits for the API.

Time is passed in (clock, sleep) so tests can use a fake clock and never really wait.
"""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from docs_copilot.config import Settings
from docs_copilot.ingest.chunker import TokenCounter
from docs_copilot.logging_setup import log_event, log_retry

logger = logging.getLogger(__name__)

RATE_WINDOW_SECONDS = 60.0
MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 60.0


class EmbeddingError(Exception):
    """The embedding request failed for good: bad input, bad answer, or retries used up."""


class InputType(StrEnum):
    """Voyage builds slightly different vectors for what is searched and what is searched for."""

    DOCUMENT = "document"  # chunks stored in the index
    QUERY = "query"  # user questions


class Embedder(Protocol):
    """Anything that turns texts into vectors. Tests and the pipeline depend only on this."""

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[list[float]]: ...


@dataclass(frozen=True)
class Batch:
    texts: list[str]
    tokens: int


def make_batches(
    texts: Sequence[str], count_tokens: TokenCounter, *, max_texts: int, max_tokens: int
) -> list[Batch]:
    """Group texts in their original order into batches within both limits."""
    batches: list[Batch] = []
    current: list[str] = []
    current_tokens = 0
    for text in texts:
        tokens = count_tokens(text)
        if tokens > max_tokens:
            raise EmbeddingError(f"a text has {tokens} tokens, more than one batch ({max_tokens})")
        if current and (len(current) == max_texts or current_tokens + tokens > max_tokens):
            batches.append(Batch(current, current_tokens))
            current, current_tokens = [], 0
        current.append(text)
        current_tokens += tokens
    if current:
        batches.append(Batch(current, current_tokens))
    return batches


class RateLimiter:
    """Keeps both requests and tokens within the limits of any 60-second window.

    It remembers when each recent request was sent and how many tokens it had. Before a new
    request it drops entries older than 60 seconds; if the new request would still go over a
    limit, it sleeps until the oldest entry leaves the window and checks again.
    """

    def __init__(
        self,
        requests_per_minute: int,
        tokens_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.clock = clock
        self.sleep = sleep
        self.sent: deque[tuple[float, int]] = deque()  # (time sent, tokens)

    def wait_for(self, tokens: int) -> None:
        if tokens > self.tokens_per_minute:
            raise ValueError(f"{tokens} tokens can never fit into {self.tokens_per_minute}/min")
        while True:
            now = self.clock()
            while self.sent and now - self.sent[0][0] >= RATE_WINDOW_SECONDS:
                self.sent.popleft()
            used_tokens = sum(sent_tokens for _, sent_tokens in self.sent)
            if (
                len(self.sent) < self.requests_per_minute
                and used_tokens + tokens <= self.tokens_per_minute
            ):
                self.sent.append((now, tokens))
                return
            self.sleep(self.sent[0][0] + RATE_WINDOW_SECONDS - now)


class EmbeddingItem(BaseModel):
    embedding: list[float]
    index: int


class Usage(BaseModel):
    total_tokens: int


class EmbeddingResponse(BaseModel):
    """The part of the Voyage answer we use. pydantic checks its shape at the boundary."""

    data: list[EmbeddingItem]
    usage: Usage


class VoyageEmbedder:
    def __init__(
        self,
        client: httpx.Client,
        *,
        api_key: str,
        url: str,
        model: str,
        dimensions: int,
        max_batch_texts: int,
        max_batch_tokens: int,
        count_tokens: TokenCounter,
        rate_limiter: RateLimiter,
        price_per_million_tokens: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.url = url
        self.model = model
        self.dimensions = dimensions
        self.max_batch_texts = max_batch_texts
        self.max_batch_tokens = max_batch_tokens
        self.count_tokens = count_tokens
        self.rate_limiter = rate_limiter
        self.price_per_million_tokens = price_per_million_tokens
        self.sleep = sleep
        self.total_tokens = 0  # tokens billed so far, as reported by the API

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[list[float]]:
        """Vectors for `texts`, in the same order."""
        vectors: list[list[float]] = []
        batches = make_batches(
            texts,
            self.count_tokens,
            max_texts=self.max_batch_texts,
            max_tokens=self.max_batch_tokens,
        )
        for batch in batches:
            self.rate_limiter.wait_for(batch.tokens)
            vectors.extend(self.embed_batch(batch.texts, input_type))
        return vectors

    def embed_batch(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        body = {
            "input": texts,
            "model": self.model,
            "input_type": input_type.value,
            # The API cuts over-long texts silently by default. An error is better.
            "truncation": False,
            "output_dimension": self.dimensions,
        }
        started = time.perf_counter()
        response = self.post_with_retries(body)
        try:
            parsed = EmbeddingResponse.model_validate_json(response.content)
        except ValidationError as error:
            raise EmbeddingError(f"unexpected answer from {self.url}: {error}") from error

        vectors = vectors_in_input_order(parsed, len(texts), self.dimensions)
        self.total_tokens += parsed.usage.total_tokens
        cost = parsed.usage.total_tokens * self.price_per_million_tokens / 1_000_000
        log_event(
            logger,
            "embedding.call",
            model=self.model,
            texts=len(texts),
            tokens=parsed.usage.total_tokens,
            cost_usd=cost,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        return vectors

    def post_with_retries(self, body: dict[str, object]) -> httpx.Response:
        """POST the batch. Retry on 429 (rate limit), 5xx and network errors with exponential
        backoff, or after the time in the Retry-After header when the API sends one."""
        last_problem = ""
        last_response: httpx.Response | None = None  # kept for its Retry-After header
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                wait_s = retry_delay(attempt - 1, last_response)
                log_retry("embedding.retry", self.url, attempt, last_problem, wait_s)
                self.sleep(wait_s)
            last_response = None
            try:
                response = self.client.post(self.url, json=body, headers=self.headers)
            except httpx.TransportError as error:
                last_problem = f"network error: {error}"
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_response = response
                last_problem = f"HTTP {response.status_code}"
                continue
            if response.status_code >= 400:
                raise EmbeddingError(f"HTTP {response.status_code}: {error_detail(response)}")
            return response
        raise EmbeddingError(f"gave up after {MAX_RETRIES} retries, last error: {last_problem}")


class QueryEmbedder(Protocol):
    """Turns one question into a vector. Async, so a server can do other work meanwhile."""

    async def embed_query(self, text: str) -> list[float]: ...


class VoyageQueryEmbedder:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        url: str,
        model: str,
        dimensions: int,
        price_per_million_tokens: float = 0.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.client = client
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.url = url
        self.model = model
        self.dimensions = dimensions
        self.price_per_million_tokens = price_per_million_tokens
        self.sleep = sleep

    async def embed_query(self, text: str) -> list[float]:
        body = {
            "input": [text],
            "model": self.model,
            # Voyage builds a slightly different vector for a question than for a stored
            # document, which helps the two meet in the same space.
            "input_type": InputType.QUERY.value,
            "truncation": False,
            "output_dimension": self.dimensions,
        }
        started = time.perf_counter()
        response = await self.post_with_retries(body)
        try:
            parsed = EmbeddingResponse.model_validate_json(response.content)
        except ValidationError as error:
            raise EmbeddingError(f"unexpected answer from {self.url}: {error}") from error

        [vector] = vectors_in_input_order(parsed, 1, self.dimensions)
        cost = parsed.usage.total_tokens * self.price_per_million_tokens / 1_000_000
        log_event(
            logger,
            "embedding.call",
            model=self.model,
            texts=1,
            tokens=parsed.usage.total_tokens,
            cost_usd=cost,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        return vector

    async def post_with_retries(self, body: dict[str, object]) -> httpx.Response:
        """The same retry rules as VoyageEmbedder.post_with_retries, with an async wait."""
        last_problem = ""
        last_response: httpx.Response | None = None
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                wait_s = retry_delay(attempt - 1, last_response)
                log_retry("embedding.retry", self.url, attempt, last_problem, wait_s)
                await self.sleep(wait_s)
            last_response = None
            try:
                response = await self.client.post(self.url, json=body, headers=self.headers)
            except httpx.TransportError as error:
                last_problem = f"network error: {error}"
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_response = response
                last_problem = f"HTTP {response.status_code}"
                continue
            if response.status_code >= 400:
                raise EmbeddingError(f"HTTP {response.status_code}: {error_detail(response)}")
            return response
        raise EmbeddingError(f"gave up after {MAX_RETRIES} retries, last error: {last_problem}")


def retry_delay(retry_number: int, response: httpx.Response | None) -> float:
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if retry_after is not None and retry_after.isdigit():
        return float(retry_after)
    # 1, 2, 4, 8, ... seconds, capped. 2.0 (not 2) keeps the result a float for mypy.
    return min(BACKOFF_BASE_SECONDS * 2.0**retry_number, BACKOFF_MAX_SECONDS)


def vectors_in_input_order(
    parsed: EmbeddingResponse, count: int, dimensions: int
) -> list[list[float]]:
    if len(parsed.data) != count:
        raise EmbeddingError(f"sent {count} texts, got {len(parsed.data)} vectors")
    items = sorted(parsed.data, key=lambda item: item.index)
    for item in items:
        if len(item.embedding) != dimensions:
            raise EmbeddingError(
                f"got a vector with {len(item.embedding)} dimensions, expected {dimensions}"
            )
    return [item.embedding for item in items]


def error_detail(response: httpx.Response) -> str:
    """The API's own error message ({"detail": ...}) if there is one, else the raw text."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return str(detail) if detail else response.text[:200]


def create_embedder(
    settings: Settings, client: httpx.Client, count_tokens: TokenCounter
) -> VoyageEmbedder:
    """Build the embedder from the settings. Fails early when the API key is missing."""
    if settings.voyage_api_key is None:
        raise EmbeddingError("VOYAGE_API_KEY is not set (see .env.example)")
    return VoyageEmbedder(
        client,
        api_key=settings.voyage_api_key.get_secret_value(),
        url=settings.embedding_url,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        max_batch_texts=settings.embedding_max_batch_texts,
        max_batch_tokens=settings.embedding_max_batch_tokens,
        count_tokens=count_tokens,
        rate_limiter=RateLimiter(
            settings.embedding_requests_per_minute, settings.embedding_tokens_per_minute
        ),
        price_per_million_tokens=settings.embedding_price_per_million_tokens,
    )


def create_query_embedder(settings: Settings, client: httpx.AsyncClient) -> VoyageQueryEmbedder:
    """Build the question embedder from the settings. Fails early when the API key is missing."""
    if settings.voyage_api_key is None:
        raise EmbeddingError("VOYAGE_API_KEY is not set (see .env.example)")
    return VoyageQueryEmbedder(
        client,
        api_key=settings.voyage_api_key.get_secret_value(),
        url=settings.embedding_url,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        price_per_million_tokens=settings.embedding_price_per_million_tokens,
    )
