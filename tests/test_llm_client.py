"""LLM client tests. respx replaces the Gemini API; sleeps are recorded instead of waited."""

import json

import httpx
import pytest
import respx
from pydantic import SecretStr

from docs_copilot.config import Settings
from docs_copilot.generation.llm_client import (
    Completion,
    GeminiClient,
    LLMError,
    create_llm_client,
)

URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def gemini_answer(
    parts: list[dict[str, object]],
    *,
    finish_reason: str = "STOP",
    usage: dict[str, int] | None = None,
) -> httpx.Response:
    body = {
        "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": finish_reason}
        ],
        "usageMetadata": usage
        or {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 50},
    }
    return httpx.Response(200, json=body)


class RecordedSleep:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def make_client(http: httpx.AsyncClient, sleep: RecordedSleep | None = None) -> GeminiClient:
    return GeminiClient(
        http,
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        thinking_level="MINIMAL",
        price_input_per_million=0.30,
        price_output_per_million=2.50,
        sleep=sleep or RecordedSleep(),
    )


@pytest.mark.anyio
@respx.mock
async def test_sends_system_prompt_and_question_and_returns_a_completion() -> None:
    route = respx.post(URL).mock(return_value=gemini_answer([{"text": "Use server.port [1]."}]))

    async with httpx.AsyncClient() as http:
        completion = await make_client(http).complete(
            system="Answer only from the sources.", prompt="Question?", max_output_tokens=512
        )

    request = route.calls[0].request
    assert request.headers["x-goog-api-key"] == "test-key"
    assert json.loads(request.content) == {
        "systemInstruction": {"parts": [{"text": "Answer only from the sources."}]},
        "contents": [{"role": "user", "parts": [{"text": "Question?"}]}],
        "generationConfig": {
            "maxOutputTokens": 512,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
    }
    assert isinstance(completion, Completion)
    assert completion.text == "Use server.port [1]."
    assert (completion.input_tokens, completion.output_tokens, completion.thinking_tokens) == (
        1000,
        200,
        50,
    )
    # Thinking tokens are billed like output: 1000 * 0.30 + (200 + 50) * 2.50, per million.
    assert completion.cost_usd == pytest.approx(0.000925)
    assert completion.finish_reason == "STOP"
    assert completion.model == "gemini-3.5-flash-lite"


@pytest.mark.anyio
@respx.mock
async def test_thought_parts_are_not_part_of_the_answer() -> None:
    respx.post(URL).mock(
        return_value=gemini_answer(
            [{"text": "let me think", "thought": True}, {"text": "Answer"}, {"text": " [2]."}]
        )
    )

    async with httpx.AsyncClient() as http:
        completion = await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)

    assert completion.text == "Answer [2]."


@pytest.mark.anyio
@respx.mock
async def test_cut_off_answer_is_returned_with_its_finish_reason() -> None:
    respx.post(URL).mock(
        return_value=gemini_answer([{"text": "Half an ans"}], finish_reason="MAX_TOKENS")
    )

    async with httpx.AsyncClient() as http:
        completion = await make_client(http).complete(system="s", prompt="p", max_output_tokens=4)

    assert (completion.text, completion.finish_reason) == ("Half an ans", "MAX_TOKENS")


@pytest.mark.anyio
@respx.mock
async def test_blocked_answer_without_text_is_an_error() -> None:
    respx.post(URL).mock(return_value=gemini_answer([], finish_reason="SAFETY"))

    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="SAFETY"):
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)


@pytest.mark.anyio
@respx.mock
async def test_rate_limit_is_retried_after_the_retry_after_header() -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}, json={"error": {"message": "quota"}}),
            gemini_answer([{"text": "ok"}]),
        ]
    )
    sleep = RecordedSleep()

    async with httpx.AsyncClient() as http:
        completion = await make_client(http, sleep).complete(
            system="s", prompt="p", max_output_tokens=64
        )

    assert completion.text == "ok"
    assert sleep.seconds == [7.0]


@pytest.mark.anyio
@respx.mock
async def test_server_errors_are_retried_with_exponential_backoff() -> None:
    respx.post(URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(500), gemini_answer([{"text": "ok"}])]
    )
    sleep = RecordedSleep()

    async with httpx.AsyncClient() as http:
        await make_client(http, sleep).complete(system="s", prompt="p", max_output_tokens=64)

    assert sleep.seconds == [1.0, 2.0]


@pytest.mark.anyio
@respx.mock
async def test_bad_request_is_not_retried_and_shows_the_api_message() -> None:
    route = respx.post(URL).mock(
        return_value=httpx.Response(400, json={"error": {"message": "API key not valid"}})
    )

    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="API key not valid"):
            await make_client(http).complete(system="s", prompt="p", max_output_tokens=64)

    assert route.call_count == 1


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, database_url="postgresql://x/y", **values)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_direct_gemini_needs_the_gemini_key() -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(LLMError, match="GEMINI_API_KEY"):
            create_llm_client(settings(llm_provider="gemini", gemini_api_key=None), http)


@pytest.mark.anyio
async def test_direct_gemini_can_still_be_chosen() -> None:
    async with httpx.AsyncClient() as http:
        client = create_llm_client(
            settings(llm_provider="gemini", gemini_api_key=SecretStr("k")), http
        )

    assert isinstance(client, GeminiClient)


@pytest.mark.anyio
async def test_anthropic_provider_is_planned_but_not_built_yet() -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(NotImplementedError, match="anthropic"):
            create_llm_client(settings(llm_provider="anthropic"), http)
