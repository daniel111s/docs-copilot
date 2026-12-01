"""The one place every LLM call goes through.

The rest of the code knows only `LLMClient` (a Protocol) and `Completion` (the result). Each
provider is one class behind that interface, chosen by LLM_PROVIDER in the settings:
- GeminiClient: Gemini API over plain httpx, for the answers,
- AnthropicClient: Claude over the official `anthropic` SDK, for the LLM judge in the evals.

Every call is logged with model, tokens, cost and latency, so cost per question is measured
here and nowhere else.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol, assert_never

import anthropic
import httpx
from anthropic.types import Message
from pydantic import BaseModel, Field, ValidationError

from docs_copilot.config import JudgeEffort, Settings

logger = logging.getLogger(__name__)

MAX_RETRIES = 4
ANTHROPIC_MAX_RETRIES = 5  # the SDK retries 408, 409, 429, 5xx and network errors itself
JUDGE_HTTP_TIMEOUT_SECONDS = 60.0
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 60.0


class LLMError(Exception):
    """The model call failed for good: bad request, no answer, or retries used up."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int  # the visible answer
    thinking_tokens: int  # hidden reasoning, billed like output
    cost_usd: float  # at list price
    latency_ms: float
    finish_reason: str  # why the model stopped, e.g. STOP or MAX_TOKENS


class LLMClient(Protocol):
    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        """One answer for one prompt, with usage numbers."""
        ...


# Gemini response, only the fields we read. pydantic checks the shape at the boundary.


class GeminiPart(BaseModel):
    text: str = ""
    thought: bool = False  # parts with thought=True are reasoning, not the answer


class GeminiContent(BaseModel):
    parts: list[GeminiPart] = Field(default_factory=list)


class GeminiCandidate(BaseModel):
    content: GeminiContent = Field(default_factory=GeminiContent)
    finishReason: str = "FINISH_REASON_UNSPECIFIED"  # noqa: N815 (API field name)


class GeminiUsage(BaseModel):
    promptTokenCount: int = 0  # noqa: N815
    candidatesTokenCount: int = 0  # noqa: N815
    thoughtsTokenCount: int = 0  # noqa: N815


class GeminiResponse(BaseModel):
    candidates: list[GeminiCandidate] = Field(default_factory=list)
    usageMetadata: GeminiUsage = Field(default_factory=GeminiUsage)  # noqa: N815


class GeminiClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        api_key: str,
        model: str,
        thinking_level: str,
        price_input_per_million: float,
        price_output_per_million: float,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.http = http
        self.headers = {"x-goog-api-key": api_key}
        self.model = model
        self.url = f"{base_url}/models/{model}:generateContent"
        self.thinking_level = thinking_level
        self.price_input = price_input_per_million
        self.price_output = price_output_per_million
        self.sleep = sleep

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        body: dict[str, object] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_output_tokens,
                "thinkingConfig": {"thinkingLevel": self.thinking_level},
            },
        }
        started = time.perf_counter()
        response = await self.post_with_retries(body)
        latency_ms = (time.perf_counter() - started) * 1000
        try:
            parsed = GeminiResponse.model_validate_json(response.content)
        except ValidationError as error:
            raise LLMError(f"unexpected answer from Gemini: {error}") from error
        completion = self.to_completion(parsed, latency_ms)
        log_completion(completion)
        return completion

    def to_completion(self, parsed: GeminiResponse, latency_ms: float) -> Completion:
        if not parsed.candidates:
            raise LLMError("Gemini returned no candidates")
        candidate = parsed.candidates[0]
        text = "".join(part.text for part in candidate.content.parts if not part.thought)
        if not text:
            raise LLMError(f"Gemini returned no text (finishReason={candidate.finishReason})")
        usage = parsed.usageMetadata
        billed_output = usage.candidatesTokenCount + usage.thoughtsTokenCount
        cost = (
            usage.promptTokenCount * self.price_input + billed_output * self.price_output
        ) / 1_000_000
        return Completion(
            text=text,
            model=self.model,
            input_tokens=usage.promptTokenCount,
            output_tokens=usage.candidatesTokenCount,
            thinking_tokens=usage.thoughtsTokenCount,
            cost_usd=cost,
            latency_ms=latency_ms,
            finish_reason=candidate.finishReason,
        )

    async def post_with_retries(self, body: dict[str, object]) -> httpx.Response:
        """Retry 429 (rate limit), 5xx and network errors; fail at once on other 4xx."""
        last_problem = ""
        last_response: httpx.Response | None = None  # kept for its Retry-After header
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                await self.sleep(retry_delay(attempt - 1, last_response))
            last_response = None
            try:
                response = await self.http.post(self.url, json=body, headers=self.headers)
            except httpx.TransportError as error:
                last_problem = f"network error: {error}"
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_response = response
                last_problem = f"HTTP {response.status_code}: {error_message(response)}"
                continue
            if response.status_code >= 400:
                raise LLMError(f"HTTP {response.status_code}: {error_message(response)}")
            return response
        raise LLMError(f"gave up after {MAX_RETRIES} retries, last error: {last_problem}")


class AnthropicClient:
    """Claude through the official SDK. The SDK client is passed in, so its owner closes it."""

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        *,
        model: str,
        effort: JudgeEffort,
        price_input_per_million: float,
        price_output_per_million: float,
    ) -> None:
        self.client = client
        self.model = model
        self.effort = effort
        self.price_input = price_input_per_million
        self.price_output = price_output_per_million

    async def complete(self, *, system: str, prompt: str, max_output_tokens: int) -> Completion:
        # No temperature: current Claude models reject sampling parameters. Thinking is on by
        # default (adaptive) and effort sets how much the model thinks.
        started = time.perf_counter()
        try:
            message = await self.client.messages.create(
                model=self.model,
                max_tokens=max_output_tokens,  # thinking counts toward this limit
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self.effort},
            )
        except anthropic.APIStatusError as error:
            raise LLMError(f"HTTP {error.status_code}: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError(f"network error: {error}") from error
        completion = self.to_completion(message, (time.perf_counter() - started) * 1000)
        log_completion(completion)
        return completion

    def to_completion(self, message: Message, latency_ms: float) -> Completion:
        if message.stop_reason == "refusal":
            raise LLMError("Claude refused to answer (stop_reason=refusal)")
        # Read blocks by type: a response can start with thinking blocks.
        text = "".join(block.text for block in message.content if block.type == "text")
        if not text:
            raise LLMError(f"Claude returned no text (stop_reason={message.stop_reason})")
        usage = message.usage
        # output_tokens counts everything billed as output, thinking included.
        details = usage.output_tokens_details
        thinking_tokens = details.thinking_tokens if details is not None else 0
        cost = (
            usage.input_tokens * self.price_input + usage.output_tokens * self.price_output
        ) / 1_000_000
        return Completion(
            text=text,
            model=self.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens - thinking_tokens,
            thinking_tokens=thinking_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            # Upper case, as Gemini reports it: max_tokens -> MAX_TOKENS, which answer.py checks.
            finish_reason=str(message.stop_reason).upper(),
        )


def retry_delay(retry_number: int, response: httpx.Response | None) -> float:
    """Seconds from the Retry-After header if present, else 1, 2, 4, ... capped."""
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if retry_after is not None and retry_after.isdigit():
        return float(retry_after)
    return min(BACKOFF_BASE_SECONDS * 2.0**retry_number, BACKOFF_MAX_SECONDS)


def error_message(response: httpx.Response) -> str:
    """Gemini errors look like {"error": {"message": ...}}; fall back to the raw text."""
    try:
        message = response.json().get("error", {}).get("message")
    except (ValueError, AttributeError):
        message = None
    return str(message) if message else response.text[:200]


def log_completion(completion: Completion) -> None:
    logger.info(
        "LLM %s: %d in, %d out, %d thinking tokens, $%.6f, %.0f ms, %s",
        completion.model,
        completion.input_tokens,
        completion.output_tokens,
        completion.thinking_tokens,
        completion.cost_usd,
        completion.latency_ms,
        completion.finish_reason,
    )


def create_llm_client(settings: Settings, http: httpx.AsyncClient) -> LLMClient:
    """Build the client for the configured provider. Fails early when its key is missing."""
    if settings.llm_provider == "anthropic":
        raise NotImplementedError("LLM_PROVIDER=anthropic is planned: add an AnthropicClient")
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
    return GeminiClient(
        http,
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.llm_model,
        thinking_level=settings.llm_thinking_level,
        price_input_per_million=settings.llm_price_input_per_million,
        price_output_per_million=settings.llm_price_output_per_million,
        base_url=settings.gemini_base_url,
    )


@asynccontextmanager
async def open_judge_client(settings: Settings) -> AsyncIterator[LLMClient]:
    """The judge for the answer evals, used as `async with open_judge_client(settings) as judge`.

    A context manager because each provider owns an HTTP client that must be closed at the end.
    Fails early when the provider's key is missing.
    """
    match settings.judge_provider:
        case "anthropic":
            async with open_anthropic_judge(settings) as judge:
                yield judge
        case "gemini":
            async with open_gemini_judge(settings) as judge:
                yield judge
        case _:
            assert_never(settings.judge_provider)


@asynccontextmanager
async def open_anthropic_judge(settings: Settings) -> AsyncIterator[AnthropicClient]:
    if settings.anthropic_api_key is None:
        raise LLMError("ANTHROPIC_API_KEY is not set (see .env.example)")
    async with anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value(),
        max_retries=ANTHROPIC_MAX_RETRIES,
        timeout=JUDGE_HTTP_TIMEOUT_SECONDS,
    ) as sdk:
        yield AnthropicClient(
            sdk,
            model=settings.judge_model,
            effort=settings.judge_effort,
            price_input_per_million=settings.judge_price_input_per_million,
            price_output_per_million=settings.judge_price_output_per_million,
        )


@asynccontextmanager
async def open_gemini_judge(settings: Settings) -> AsyncIterator[GeminiClient]:
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
    async with httpx.AsyncClient(timeout=JUDGE_HTTP_TIMEOUT_SECONDS) as http:
        yield GeminiClient(
            http,
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.judge_model,
            thinking_level=settings.llm_thinking_level,
            price_input_per_million=settings.judge_price_input_per_million,
            price_output_per_million=settings.judge_price_output_per_million,
            base_url=settings.gemini_base_url,
        )
