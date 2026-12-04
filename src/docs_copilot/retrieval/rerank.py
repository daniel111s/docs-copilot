"""Reranking: a second, more careful look at the candidates a first search found.

Vector search compares two vectors that were computed separately, one for the question and one
for each chunk. A reranker (a cross-encoder) reads the question and one chunk together and
scores how well that chunk answers that question. It is too slow to run over every chunk, so
it only reorders a candidate pool: RERANK_CANDIDATES chunks from vector or hybrid search.

Voyage AI's /v1/rerank endpoint is called over plain httpx, with the same retry rules as the
embedding client.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from docs_copilot.config import Settings
from docs_copilot.embeddings import MAX_RETRIES, Usage, error_detail, retry_delay
from docs_copilot.logging_setup import log_event, log_retry
from docs_copilot.retrieval.vector import RetrievedChunk

logger = logging.getLogger(__name__)

# Vector search has the expected source of every golden v2 question in its top 20; 50 leaves
# margin for harder questions (docs/decisions.md, DC-11).
RERANK_CANDIDATES = 50


class RerankError(Exception):
    """The rerank request failed for good: bad input, bad answer, or retries used up."""


class Reranker(Protocol):
    """Reorders candidate chunks for a question. Tests and the pipeline depend only on this."""

    async def rerank(
        self, question: str, chunks: Sequence[RetrievedChunk], *, k: int
    ) -> list[RetrievedChunk]: ...


class RerankItem(BaseModel):
    index: int  # position of the chunk in the list that was sent
    relevance_score: float


class RerankResponse(BaseModel):
    """The part of the Voyage answer we use. pydantic checks its shape at the boundary."""

    data: list[RerankItem]
    usage: Usage


class VoyageReranker:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        url: str,
        model: str,
        price_per_million_tokens: float = 0.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.client = client
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.url = url
        self.model = model
        self.price_per_million_tokens = price_per_million_tokens
        self.sleep = sleep

    async def rerank(
        self, question: str, chunks: Sequence[RetrievedChunk], *, k: int
    ) -> list[RetrievedChunk]:
        """The best k of `chunks` by the reranker's score, best first. Scores are its scores."""
        if k <= 0:
            raise ValueError("k must be positive")
        if not chunks:
            return []
        top_k = min(k, len(chunks))
        body = {
            "query": question,
            # The chunk text already starts with its heading lines, the same text that was
            # embedded, so the reranker knows which section a chunk comes from.
            "documents": [chunk.content for chunk in chunks],
            "model": self.model,
            "top_k": top_k,
            # The API cuts over-long texts silently by default. An error is better.
            "truncation": False,
        }
        started = time.perf_counter()
        response = await self.post_with_retries(body)
        try:
            parsed = RerankResponse.model_validate_json(response.content)
        except ValidationError as error:
            raise RerankError(f"unexpected answer from {self.url}: {error}") from error

        items = checked_items(parsed.data, candidates=len(chunks), expected=top_k)
        cost = parsed.usage.total_tokens * self.price_per_million_tokens / 1_000_000
        log_event(
            logger,
            "rerank.call",
            model=self.model,
            documents=len(chunks),
            tokens=parsed.usage.total_tokens,
            cost_usd=cost,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        return [replace(chunks[item.index], score=item.relevance_score) for item in items]

    async def post_with_retries(self, body: dict[str, object]) -> httpx.Response:
        """POST the request. Retry on 429, 5xx and network errors, like the embedding client."""
        last_problem = ""
        last_response: httpx.Response | None = None  # kept for its Retry-After header
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                wait_s = retry_delay(attempt - 1, last_response)
                log_retry("rerank.retry", self.url, attempt, last_problem, wait_s)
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
                raise RerankError(f"HTTP {response.status_code}: {error_detail(response)}")
            return response
        raise RerankError(f"gave up after {MAX_RETRIES} retries, last error: {last_problem}")


def checked_items(items: list[RerankItem], *, candidates: int, expected: int) -> list[RerankItem]:
    """The items best first, after checking that they match what was sent.

    An index outside the list or a chunk returned twice would put the wrong chunk into the
    context, so both are errors. Equal scores keep the candidate order, so the result does not
    depend on how the API happened to order them.
    """
    if len(items) != expected:
        raise RerankError(f"asked for {expected} results, got {len(items)} results")
    seen: set[int] = set()
    for item in items:
        if not 0 <= item.index < candidates:
            raise RerankError(f"got index {item.index}, but only {candidates} chunks were sent")
        if item.index in seen:
            raise RerankError(f"got index {item.index} twice")
        seen.add(item.index)

    def best_first(item: RerankItem) -> tuple[float, int]:
        return (-item.relevance_score, item.index)

    return sorted(items, key=best_first)


def create_reranker(settings: Settings, client: httpx.AsyncClient) -> VoyageReranker:
    """Build the reranker from the settings. Fails early when the API key is missing."""
    if settings.voyage_api_key is None:
        raise RerankError("VOYAGE_API_KEY is not set (see .env.example)")
    return VoyageReranker(
        client,
        api_key=settings.voyage_api_key.get_secret_value(),
        url=settings.reranker_url,
        model=settings.reranker_model,
        price_per_million_tokens=settings.reranker_price_per_million_tokens,
    )
